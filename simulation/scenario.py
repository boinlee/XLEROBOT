"""Replay and render the supplied cafe/logistics USD animation in Isaac Sim."""
import argparse
import json
import math
from pathlib import Path
import traceback

ROOT = Path(__file__).resolve().parent
FILES = {'xlerobot': 'xlerobot_cafe_scenario.usda', 'lekiwi': 'lekiwi_logistics_scenario.usda', 'room': 'room_scene.usda'}
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('scenario', choices=['xlerobot'])
p.add_argument('--mode', choices=['play', 'check', 'record'], default='play')
p.add_argument('--headless', action='store_true')
p.add_argument('--camera', choices=['cine', 'overview', 'worktop', 'plate'], default='cine')
p.add_argument('--task', type=int, help='Only this task/step, numbered from 1')
p.add_argument('--start', type=int)
p.add_argument('--end', type=int)
p.add_argument('--stride', type=int, default=1)
p.add_argument('--width', type=int, default=1280)
p.add_argument('--height', type=int, default=720)
p.add_argument('--subframes', type=int, default=4)
p.add_argument('--out', type=Path, default=ROOT / 'results')
p.add_argument('--once', action='store_true', help='Exit after one playback')
args = p.parse_args()
if args.scenario == "xlerobot": args.scenario = "room"
if args.scenario == 'both' and args.mode == 'play':
    p.error('Choose one scenario for interactive playback')
if min(args.stride, args.width, args.height, args.subframes) < 1:
    p.error('stride, resolution and subframes must be positive')
if args.headless and args.mode == 'play' and not args.once:
    p.error('Headless playback requires --once')

from isaacsim import SimulationApp
app = SimulationApp({'headless': args.headless, 'width': args.width, 'height': args.height,
                     'renderer': 'RaytracedLighting'})
exit_code = 0
try:
    import numpy as np
    from PIL import Image
    import omni.usd
    import omni.timeline
    import omni.replicator.core as rep
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    rep.orchestrator.set_capture_on_play(False)
    ctx = omni.usd.get_context()
    tl = omni.timeline.get_timeline_interface()
    camera = '/World/' + {'cine':'CineCamera','overview':'OverviewCamera','worktop':'WorktopCamera','plate':'PlateCamera'}[args.camera]
    keys = ['room', 'lekiwi'] if args.scenario == 'both' else [args.scenario]
    for key in keys:
        folder = ROOT / 'source' / key
        anim_path=ROOT/'source/lekiwi_measured/anim.json' if key=='lekiwi' and (ROOT/'source/lekiwi_measured/anim.json').exists() else folder/'anim.json'
        anim = json.loads(anim_path.read_text())
        scene_path=ROOT/'source/lekiwi_measured/scene.json' if key=='lekiwi' and (ROOT/'source/lekiwi_measured/scene.json').exists() else folder/'scene.json'
        scene = json.loads(scene_path.read_text())
        frames = anim['frames']
        index_key = 'ti' if key != 'lekiwi' else 'si'
        titles = scene['tasks' if key != 'lekiwi' else 'steps']
        segments = []
        for i, frame in enumerate(frames):
            task = frame[index_key]
            if not segments or segments[-1]['index'] != task:
                segments.append({'index': task, 'task': task + 1, 'title': titles[task]['t'], 'start': i, 'end': i})
            segments[-1]['end'] = i
        selected = [s for s in segments if args.task is None or s['task'] == args.task]
        if not selected:
            raise ValueError(f'Unknown task: {args.task}')
        start = selected[0]['start'] if args.start is None else args.start
        end = selected[-1]['end'] if args.end is None else args.end
        if not 0 <= start <= end < len(frames):
            raise ValueError(f'Invalid frame range {start}..{end}')
        usd = ROOT / f'{key}_scene.usda'
        print(f'SCENARIO_OPEN {key} {usd}', flush=True)
        if not ctx.open_stage(str(usd)):
            raise RuntimeError(f'Cannot open {usd}')
        for _ in range(60):
            app.update()
        stage = ctx.get_stage()
        fps = stage.GetTimeCodesPerSecond()
        if stage.GetEndTimeCode() != len(frames) - 1 or fps != anim['fps']:
            raise RuntimeError('USD/animation frame count or FPS mismatch')
        if args.camera == 'worktop':
            if key != 'room':
                raise ValueError('Worktop camera requires the room scenario')
            config=json.loads((ROOT/'room/dimensions.json').read_text())
            y=config['worktop']['center_y']
            cam=UsdGeom.Camera.Define(stage,camera)
            cam.CreateFocalLengthAttr(20); cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
            cam.CreateHorizontalApertureAttr(20.955); cam.CreateVerticalApertureAttr(20.955*9/16)
            x=config['worktop']['wall_x']-config['worktop']['depth']/2
            transform=Gf.Matrix4d().SetLookAt(Gf.Vec3d(x,y,2.25),Gf.Vec3d(x,y,.72),Gf.Vec3d(1,0,0)).GetInverse()
            UsdGeom.Xformable(cam).AddTransformOp().Set(transform)
        if args.camera == 'plate':
            if key != 'room': raise ValueError('Plate camera requires room')
            config=json.loads((ROOT/'room/dimensions.json').read_text())
            y=config['worktop']['center_y']
            cam=UsdGeom.Camera.Define(stage,camera)
            cam.CreateFocalLengthAttr(24);cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
            transform=Gf.Matrix4d().SetLookAt(Gf.Vec3d(-.58,y+.53,1.05),Gf.Vec3d(-.24,y+.19,.77),Gf.Vec3d(0,0,1)).GetInverse()
            UsdGeom.Xformable(cam).AddTransformOp().Set(transform)
        if not stage.GetPrimAtPath(camera).IsA(UsdGeom.Camera):
            raise RuntimeError(f'Missing camera {camera}')
        tl.stop()
        tl.set_current_time(start / fps)
        report = {'scenario': key, 'usd': str(usd), 'fps': fps, 'frames': len(frames),
                  'camera': camera, 'segments': segments, 'mode': 'authored_animation',
                  'selected_start': start, 'selected_end': end, 'stride': args.stride,
                  'output_fps': fps / args.stride,
                  'meshes': 0, 'rigid_bodies': 0, 'missing_textures': [], 'unbound_meshes': [],
                  'animated_attributes': 0, 'captures': []}
        for prim in stage.Traverse():
            report['rigid_bodies'] += int(prim.HasAPI(UsdPhysics.RigidBodyAPI))
            if prim.IsA(UsdGeom.Mesh):
                report['meshes'] += 1
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if not material:
                    report['unbound_meshes'].append(str(prim.GetPath()))
            for attr in prim.GetAttributes():
                if attr.GetNumTimeSamples():
                    report['animated_attributes'] += 1
                if attr.GetTypeName().isArray:
                    continue
                if str(attr.GetTypeName()) == 'asset':
                    asset = attr.Get()
                    if asset and asset.path and not asset.resolvedPath:
                        report['missing_textures'].append(asset.path)
        if report['missing_textures'] or report['unbound_meshes']:
            raise RuntimeError(f'Unresolved textures/materials: {report}')
        if args.mode == 'check':
            names = ['right_gripper_frame_link', 'left_gripper_frame_link'] if key != 'lekiwi' else ['gripper_frame_link']
            tips = [next(prim for prim in stage.Traverse() if prim.GetName() == name) for name in names]
            errors = []
            for fr, frame in enumerate(frames):
                cache = UsdGeom.XformCache(Usd.TimeCode(fr))
                for i, prim in enumerate(tips):
                    pos = np.array(cache.GetLocalToWorldTransform(prim).ExtractTranslation())
                    x, y, z = frame['tip'][i * 3:i * 3 + 3]
                    errors.append(float(np.linalg.norm(pos - np.array([x, -z, y]))))
            report['tip_verification'] = {'frames_checked': len(frames), 'tips_per_frame': len(tips),
                                          'max_error_mm': max(errors) * 1000}
            if not np.isfinite(errors).all() or max(errors) > 0.001:
                raise RuntimeError(f'Gripper trajectory mismatch: {report["tip_verification"]}')
        output = args.out.resolve() / key
        output.mkdir(parents=True, exist_ok=True)
        if args.mode == 'play':
            from omni.kit.viewport.utility import get_active_viewport
            viewport = get_active_viewport()
            if viewport:
                viewport.camera_path = camera
            tl.set_start_time(start / fps)
            tl.set_end_time((end + 1) / fps)
            tl.set_looping(not args.once)
            tl.play()
            print(f'SCENARIO_READY {key} range={start}..{end} fps={fps}', flush=True)
            began = False
            while app.is_running():
                app.update()
                began = began or tl.is_playing()
                if args.once and began and not tl.is_playing():
                    break
        else:
            if args.mode == 'check':
                capture_frames = sorted({start, end, *[(s['start'] + s['end']) // 2 for s in selected
                                                      if start <= (s['start'] + s['end']) // 2 <= end]})
            else:
                capture_frames = range(start, end + 1, args.stride)
            rp = rep.create.render_product(camera, (args.width, args.height))
            rgb = rep.annotators.get('rgb')
            rgb.attach(rp)
            # Keep simulation time fixed: only authored USD samples drive the scene.
            for fr in capture_frames:
                tl.set_current_time(fr / fps)
                app.update()
                rep.orchestrator.step(rt_subframes=args.subframes, delta_time=0.0, pause_timeline=True)
                data = np.asarray(rgb.get_data())
                if data.shape[:2] != (args.height, args.width) or data.size == 0:
                    raise RuntimeError(f'Invalid render buffer: {data.shape}')
                if float(data[..., :3].std()) < 1.0:
                    raise RuntimeError(f'Blank render at {fr}')
                actual = tl.get_current_time() * fps
                if not math.isclose(actual, fr, abs_tol=0.01):
                    raise RuntimeError(f'Timeline drift: {fr} -> {actual}')
                path = output / f'f{fr:05d}.png'
                if path.exists():
                    raise FileExistsError(f'Use a different --out directory: {path}')
                Image.fromarray(data[..., :3]).save(path)
                report['captures'].append({'frame': fr, 'task': frames[fr][index_key] + 1,
                                           'path': str(path), 'std': round(float(data[..., :3].std()), 3)})
                print(f'CAPTURE {key} {fr}/{end} task={frames[fr][index_key] + 1}', flush=True)
            rgb.detach()
            rp.destroy()
            rep.orchestrator.wait_until_complete()
        (output / f'{args.mode}_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(f'SCENARIO_DONE {key} captures={len(report["captures"])}', flush=True)
except BaseException:
    traceback.print_exc()
    exit_code = 1
finally:
    app.close()
if exit_code:
    raise SystemExit(exit_code)
