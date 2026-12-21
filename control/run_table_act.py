"""Supervised table-clearing ACT rollout. Unselected joints hold the initial pose."""
import os
import argparse
from collections import deque
from contextlib import ExitStack
import json
import sys
from pathlib import Path
import shlex
import signal
import subprocess
import time

import cv2
import numpy as np
import torch

from arm_teleop_common import keys, validate_positions
from cloth_observation import CLOTH_TASKS, cloth_mask, cloth_observation
from infer_live_table import table_observation
from infer_recorded_act import load_policy
from recording.camera_client import CameraStream
from teleop_leaders import receive, send
from table_sort_control import TableSort
from table_targets import detect
from stain_completion import CLEAR_SECONDS, LiveWipeCompletion, WipeRegion
from wipe_stroke import WipeStroke

RETURN_SECONDS = 5.0


def send_arm_step(proc, command, seq, goal, names, motion):
    reply = send(proc, {"command": command, "seq": seq, "positions": dict(zip(names, goal.tolist()))})
    if reply.get("status") != "ok" or reply.get("seq") != seq or reply.get("motion") is not motion:
        raise RuntimeError("팔로워 응답 불일치")
    positions = validate_positions(reply["positions"], names)
    feedback = np.array([positions[n] for n in names])
    if motion and np.max(np.abs(goal-feedback)) > 18:
        raise RuntimeError("팔로워 목표 추종 오차로 중지")
    return reply, positions, feedback


def return_after_wiping(proc, camera, seq, previous, initial, positions, names, selected, motion, deadline, log,
                        observe_return):
    # Preserve the cloth grip and coordinate all moving joints along one bounded ramp.
    joints = selected & np.array([not n.endswith("gripper.pos") for n in names])
    start = previous.copy()
    delta = np.where(joints, initial-start, 0.0)
    measured = np.array([positions[n] for n in names])
    for i, name in enumerate(names):
        if joints[i] and name.endswith("wrist_roll.pos") and max(abs(delta[i]), abs(initial[i]-measured[i])) > 100:
            raise ValueError("손목 회전 복귀 거리가 반 바퀴를 넘습니다.")
    distance = float(np.max(np.abs(delta)))
    travel = 0.0
    stable = 0
    began = last_tick = time.monotonic()
    deadline = min(deadline, began + RETURN_SECONDS)
    error = float(np.max(np.abs((initial-measured)[joints])))
    print("닦기 종료 · 시작 웅크린 자세로 복귀 중", flush=True)
    print(json.dumps(dict(event="return_start", target={n: initial[i] for i,n in enumerate(names) if joints[i]})), file=log)
    while time.monotonic() < deadline:
        images, timing = camera.frames()
        observe_return(images["head"], timing["head"]["pi_capture_time"])
        tick = time.monotonic()
        if tick >= deadline:
            break
        if tick-last_tick > .45:
            raise RuntimeError("자세 복귀 제어 지연으로 중지")
        travel = min(distance, travel + 35 * min(tick-last_tick, 1/30))
        goal = start + delta * (travel/distance) if distance else start
        last_tick = tick
        seq += 1
        _, _, measured = send_arm_step(proc, "update", seq, goal, names, motion)
        error = float(np.max(np.abs((initial-measured)[joints])))
        stable = stable+1 if travel >= distance and error <= 3 else 0
        if stable >= 5:
            break
        time.sleep(max(0, min(deadline-tick, 1/30) - (time.monotonic()-tick)))
    reached = motion and stable >= 5
    print(json.dumps(dict(event="return_end", reached=reached, motion=motion, max_error=error,
                          duration_s=round(time.monotonic()-began, 3))), file=log)
    print(f"웅크린 자세 복귀 {'확인' if reached else '미확인'} · 최대 실측 오차 {error:.1f}", flush=True)


class LeftClothRelease:
    """Delay the first reopening after an observed open-close cycle (0 = closed)."""

    def __init__(self, delay):
        self.delay = delay
        self.opened = False
        self.closed_goal = None
        self.release_at = None
        self.finished = False

    def update(self, target, measured, previous_goal, now):
        if self.finished:
            return target
        if self.closed_goal is None:
            self.opened |= measured >= 18
            if not self.opened or measured > 8 or previous_goal > 8:
                return target
            self.closed_goal = previous_goal
        # Cap reopening at the last commanded grip. Never request extra closing force.
        self.closed_goal = min(self.closed_goal, previous_goal)
        if target <= self.closed_goal + 2:
            self.release_at = None
            return min(target, self.closed_goal)
        if self.release_at is None:
            self.release_at = now + self.delay
            print(f"왼집게 열기 요청: {self.delay:.2f}초 대기", flush=True)
        if now < self.release_at:
            return self.closed_goal
        self.finished = True
        print("왼집게 열기 대기 완료", flush=True)
        return target


def predict_chunk(policy, pre, post, args, image, positions, require_target, sorter=None, captured=None, wipe_region=None):
    if args.task in CLOTH_TASKS:
        obs, boxes = cloth_observation(image, positions, task=args.task, wipe_region=wipe_region)
        if require_target and args.task == "stain_wiping" and not all(w and h for _, _, w, h in boxes.values()):
            raise ValueError("시작 자세에서 행주와 얼룩이 모두 보여야 합니다")
    else:
        scene = detect(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), args.no_trash, sorter.tray if sorter else None)
        if sorter is not None:
            sorter.observe(image, scene[0], scene[1], captured, positions, keys(("left", "right")))
        selected = sorter.visible if sorter is not None else next(
            (o for group in scene[0].values() for o in group), None)
        obs, boxes, _, _, _ = table_observation(image, positions, scene=scene, selected=selected, target_only=True)
    if require_target and not any(w and h for _, _, w, h in boxes.values()):
        raise ValueError("화면에서 집기 대상이 검출되지 않았습니다")
    chunk = post(policy.predict_action_chunk(pre(obs))[0]).cpu().numpy()
    if chunk.shape != (policy.config.chunk_size, 12) or not np.isfinite(chunk).all():
        raise ValueError("모델 출력 오류")
    return chunk


@torch.inference_mode()
def run(args):
    policy, pre, post = load_policy(args.task)
    names = keys(("left", "right"))
    project = os.environ['XLE_REMOTE_ROOT']
    remote = [os.environ['XLE_REMOTE_PYTHON'], "-u", project+"/control/arm_teleop_host.py",
              project+"/hardware.json", "--side", "both", "--gain", "1", "--rate", "35"]
    faster_close = args.task == "table_clearing" and args.side in ("both", "right")
    if faster_close:
        remote.extend(["--right-close-rate", str(args.right_close_rate)])
    if args.motion:
        if input(f"양팔 작업 공간을 비우고 비상정지와 종료 후 팔 받침을 준비하세요. {args.side} 실행 ARM: ").strip() != "ARM":
            return
        remote.append("--motion")
    ssh = ["ssh", "-T", "-i", str(args.identity), "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
           "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=2",
           "-o", "ServerAliveCountMax=2", args.host, shlex.join(remote)]
    with CameraStream(args.host, args.identity, ["top"]) as camera:
        time.sleep(3)
        wipe_region = WipeRegion() if args.task == "stain_wiping" else None
        if args.task in CLOTH_TASKS:
            frame = camera.frames()[0]["head"]
            if wipe_region is not None:
                until = time.monotonic() + 1
                while time.monotonic() < until:
                    frame = camera.frames()[0]["head"]
                    stain = wipe_region.mask(frame, initialize=True)
                    time.sleep(.02)
                if not stain.any():
                    raise ValueError("책상 중앙의 얼룩이 검출되지 않았습니다")
            mask = cloth_mask(frame, wiping=wipe_region is not None)
            x, y, w, h = cv2.boundingRect(mask)
            if not w:
                raise ValueError("행주 미검출")
            image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.rectangle(image, (x,y), (x+w-1,y+h-1), (0,255,0), 2)
            preview = "cloth-place-live.jpg" if args.task == "cloth_placing" else "cloth-pick-live.jpg"
            if wipe_region is not None:
                x, y, w, h = cv2.boundingRect(stain)
                cv2.rectangle(image, (x,y), (x+w-1,y+h-1), (0,0,255), 2)
                preview = "stain-wipe-live.jpg"
            path = Path(__file__).resolve().parent/"reports"/preview
            if not cv2.imwrite(str(path), image):
                raise IOError(path)
            print(f"행주 검출 미리보기: {path}", flush=True)
            if wipe_region is not None:
                print("초록 박스는 오른손의 행주, 빨간 박스는 책상 위 얼룩입니다.", flush=True)
                print("웅크린 기본 자세에서 시작하세요. 시작 관절 위치를 복귀 기준으로 사용합니다.", flush=True)
            if args.motion and input("사진에서 대상과 양팔 공간을 확인했으면 ARM: ").strip() != "ARM":
                return
        with ExitStack() as files, subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            wipe_log = None
            try:
                ready = receive(proc, 60)
                if ready.get("status") != "ready" or ready.get("motion") is not args.motion or ready.get("side") != "both":
                    raise RuntimeError("호스트 준비 확인 실패")
                positions = validate_positions(ready["positions"], names)
                initial = np.array([positions[n] for n in names])
                previous = initial.copy()
                left_gripper = names.index("left_arm_gripper.pos")
                right_gripper = names.index("right_arm_gripper.pos")
                right_pan = names.index("right_arm_shoulder_pan.pos")
                right_lift = names.index("right_arm_shoulder_lift.pos")
                stroke = WipeStroke() if wipe_region is not None and args.side in ("right", "both") else None
                min_step = np.full(len(names), -35/30)
                if faster_close:
                    min_step[right_gripper] = -args.right_close_rate/30
                release = LeftClothRelease(args.left_release_delay) if args.left_release_delay else None
                selected = np.array([args.side == "both" or n.startswith(args.side+"_") for n in names])
                lower = np.array([0 if n.endswith("gripper.pos") else -100 for n in names])
                plans = deque()
                seq = 0
                # The Pi enables torque only on begin. Discard this cold-start prediction.
                sorter = TableSort(args.side, args.no_trash) if args.task == "table_clearing" else None
                images, timing = camera.frames()
                warmup_start = time.monotonic()
                predict_chunk(policy, pre, post, args, images["head"], positions, require_target=sorter is None, wipe_region=wipe_region,
                              sorter=sorter, captured=timing["head"]["pi_capture_time"])
                print(f"토크 OFF 상태에서 추론 준비 완료 ({time.monotonic()-warmup_start:.3f}초)", flush=True)
                if wipe_region is not None:
                    completion = LiveWipeCompletion()
                    log_path = Path(__file__).resolve().parent / "reports" / f"stain-wipe-{time.time_ns()}.jsonl"
                    wipe_log = files.enter_context(log_path.open("x", encoding="utf-8", buffering=1))
                    print(f"얼룩 판정 기록: {log_path}", flush=True)
                    print(json.dumps(dict(event="start", motion=args.motion, limit_s=args.seconds,
                                          required_clear_s=CLEAR_SECONDS)), file=wipe_log)
                started = time.monotonic()
                def record_stain(captured, phase):
                    previous_status = completion.status
                    completion.observe(wipe_region, captured)
                    print(json.dumps(dict(event="observation", phase=phase, elapsed_s=round(time.monotonic()-started, 3),
                                          capture_time=captured, visible_pixels=wipe_region.visible_pixels,
                                          occluded=wipe_region.occluded, status=completion.status,
                                          clear_s=round(completion.clear_seconds, 3)), ensure_ascii=False), file=wipe_log)
                    if completion.status != previous_status:
                        status = "얼룩 미검출 · 3초 대기" if completion.status == "소실 확인 중" else completion.status
                        print(f"얼룩 판정: {status} ({completion.clear_seconds:.1f}초)", flush=True)

                def observe_return(image, captured, phase="return"):
                    # Preserve an already confirmed result and sample at camera time.
                    if completion.clear_seconds >= CLEAR_SECONDS:
                        return
                    if completion.last_capture is not None and 0 <= captured-completion.last_capture < .1:
                        return
                    wipe_region.mask(image)
                    record_stain(captured, phase)

                deadline = started + args.seconds
                wipe_deadline = deadline - RETURN_SECONDS if wipe_log is not None else deadline
                if sorter is not None:
                    sorter = TableSort(args.side, args.no_trash)
                epoch = None
                while time.monotonic() < wipe_deadline:
                    images, timing = camera.frames()
                    stamp = time.monotonic()
                    chunk = predict_chunk(policy, pre, post, args, images["head"], positions, require_target=seq == 0 and sorter is None,
                                          sorter=sorter, captured=timing["head"]["pi_capture_time"], wipe_region=wipe_region)
                    if sorter is not None:
                        if sorter.event:
                            print(sorter.event, flush=True)
                            sorter.event = ""
                        if sorter.kind is None:
                            print("선택한 작업 순서 종료 · 트레이 미검출 확인", flush=True)
                            break
                        if sorter.epoch != epoch:
                            plans.clear()
                            epoch = sorter.epoch
                    inference_seconds = time.monotonic() - stamp
                    if wipe_log is not None:
                        captured = timing["head"]["pi_capture_time"]
                        record_stain(captured, "wipe")
                        if completion.clear_seconds >= CLEAR_SECONDS:
                            break
                    # Keep overlapping ACT predictions aligned at the current control step.
                    # Replacing every chunk after six actions discards the demonstrated start delay.
                    plans.append((seq, chunk))
                    for _ in range(6):
                        while plans and seq - plans[0][0] >= len(plans[0][1]):
                            plans.popleft()
                        aligned = [plan[seq - first] for first, plan in plans]
                        target = np.mean(aligned, axis=0)
                        tick = time.monotonic()
                        if tick >= wipe_deadline:
                            break
                        if tick-stamp > .45:
                            raise RuntimeError(f"영상/추론 지연으로 중지 (명령 {seq+1}, 관측 처리·추론 {inference_seconds:.3f}초, "
                                               f"명령 전까지 총 {tick-stamp:.3f}초, 제한 0.450초)")
                        if seq == 0:
                            command = "begin"
                        else:
                            command = "update"
                            # Limit each requested joint increment as well as the Pi-side velocity limit.
                            goal = np.clip(np.where(selected, target, initial), lower, 100)
                            if sorter is not None:
                                measured = np.array([positions[n] for n in names])
                                goal = np.clip(sorter.command(goal, previous, measured), lower, 100)
                            if stroke is not None:
                                goal[right_pan] = stroke.update(goal[right_pan], target[right_lift],
                                                                positions[names[right_lift]], wipe_region)
                            if release is not None:
                                goal[left_gripper] = release.update(
                                    goal[left_gripper], positions[names[left_gripper]], previous[left_gripper], tick
                                )
                            previous += np.clip(goal-previous, min_step, 35/30)
                        seq += 1
                        reply, positions, feedback = send_arm_step(proc, command, seq, previous, names, args.motion)
                        if args.task == "stain_wiping" and seq % 6 == 1:
                            if stroke is not None:
                                print(json.dumps(dict(event="pan", seq=seq, model=float(target[right_pan]),
                                                      gain=stroke.gain, goal=reply["goals"][names[right_pan]],
                                                      measured=float(feedback[right_pan]),
                                                      cloth_at_stain=wipe_region.cloth_at_stain)), file=wipe_log)
                            print(f"{seq} 오른어깨 좌우 예측 {target[right_pan]:.1f} "
                                  f"목표 {reply['goals'][names[right_pan]]:.1f} 실측 {feedback[right_pan]:.1f}", flush=True)
                        if seq % 30 == 1:
                            if sorter is not None:
                                point = sorter.target.point if sorter.target else None
                                tip = np.rint(sorter.tip).astype(int).tolist() if sorter.tip is not None else None
                                print(f"{seq} 작업대 {sorter.kind} {sorter.phase} · 목표 픽셀 {point} "
                                      f"집게 추정 {tip} · 근접 관측 {sorter.aligned}", flush=True)
                            goals = np.array([reply["goals"][n] for n in names])
                            if faster_close:
                                print(f"{seq} 오른집게 예측 {target[right_gripper]:.1f} "
                                      f"목표 {goals[right_gripper]:.1f} 실측 {feedback[right_gripper]:.1f}", flush=True)
                            for i, side in enumerate(("왼팔", "오른팔")):
                                arm = slice(6*i, 6*i+6)
                                joint = 6*i + int(np.argmax(np.abs(goals[arm]-initial[arm])))
                                print(f"{seq} {side} {names[joint]} 시작 {initial[joint]:.1f} "
                                      f"예측 {target[joint]:.1f} 목표 {goals[joint]:.1f} 실측 {feedback[joint]:.1f}", flush=True)
                        time.sleep(max(0, 1/30 - (time.monotonic()-tick)))
                if sorter is not None and sorter.kind is not None:
                    raise RuntimeError(f"시간 만료 · {sorter.kind} ({sorter.phase}) 완료 미확인")
                if wipe_log is not None and seq:
                    return_after_wiping(proc, camera, seq, previous, initial, positions, names,
                                        selected, args.motion, deadline, wipe_log, observe_return)
                elif wipe_log is not None:
                    print("닦기 동작 시작 전 종료 · 복귀 동작 생략", flush=True)
            finally:
                original_error = sys.exc_info()[1]
                try:
                    stopped = send(proc, {"command":"stop"})
                    if stopped.get("status") != "stopped" or stopped.get("torque_off_verified") is not True:
                        raise RuntimeError("토크 OFF 확인 실패")
                    print("양팔 토크 OFF 확인 완료", flush=True)
                    if original_error is None and wipe_log is not None and seq and completion.clear_seconds < CLEAR_SECONDS:
                        print("팔 동작 종료 · 카메라로 얼룩 최종 확인 중", flush=True)
                        camera_deadline = time.monotonic() + CLEAR_SECONDS + .5
                        while time.monotonic() < camera_deadline and completion.clear_seconds < CLEAR_SECONDS:
                            images, timing = camera.frames()
                            observe_return(images["head"], timing["head"]["pi_capture_time"], "torque_off")
                            time.sleep(.05)
                except Exception as error:
                    if original_error is None:
                        raise
                    original_error.add_note(f"종료 중 토크 OFF 확인 실패: {error}")
                finally:
                    proc.stdin.close()
                    if wipe_log is not None:
                        error = original_error or sys.exc_info()[1]
                        if error is not None:
                            reason = "중단"
                        elif completion.clear_seconds >= CLEAR_SECONDS:
                            reason = "얼룩 소실 확인"
                        else:
                            reason = "시간 만료 · 소실 미확인"
                        print(json.dumps(dict(event="end", reason=reason), ensure_ascii=False), file=wipe_log)
                        print(f"얼룩 닦기 종료: {reason}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("table_clearing", *CLOTH_TASKS), default="table_clearing")
    parser.add_argument("--side", choices=("both","left","right"), default="both")
    parser.add_argument("--motion", action="store_true")
    parser.add_argument("--right-close-rate", type=float, default=70, metavar="RATE",
                        help="작업대 오른집게 닫힘 목표 속도 상한 (정규화 단위/초, 기본 70, 기존 35)")
    parser.add_argument("--left-release-delay", type=float, metavar="SECONDS",
                        help="왼집게 첫 재개방 지연 (0~1초, 양팔 행주 집기 기본 0.5초, 0으로 해제)")
    parser.add_argument("--seconds", type=float, help="최대 실행 시간(초). 얼룩 닦기 기본 40초(마지막 5초 복귀), 행주 내려놓기 17초, 그 외 70초")
    parser.add_argument("--no-trash", action="store_true", help="Encode trash as absent for a cup/plate-only scene")
    parser.add_argument("--host", default=os.getenv('XLE_HOST'))
    parser.add_argument("--identity", type=Path, default=os.getenv('XLE_IDENTITY'))
    args = parser.parse_args()
    if args.seconds is None:
        args.seconds = {"cloth_placing": 17, "stain_wiping": 40}.get(args.task, 70)
    if not 0 < args.right_close_rate <= 70:
        parser.error("--right-close-rate must be in (0,70]")
    if args.left_release_delay is None:
        args.left_release_delay = 0.5 if (args.task, args.side) == ("cloth_picking", "both") else 0.0
    if not 0 <= args.left_release_delay <= 1:
        parser.error("--left-release-delay must be in [0,1]")
    if args.left_release_delay and (args.task, args.side) != ("cloth_picking", "both"):
        parser.error("--left-release-delay requires --task cloth_picking --side both")
    max_seconds = 90 if args.task == "table_clearing" else 70
    if not 0 < args.seconds <= max_seconds:
        parser.error(f"--seconds must be in (0,{max_seconds}] for {args.task}")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    run(args)
