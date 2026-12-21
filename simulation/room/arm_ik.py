"""Retarget a USD arm chain without moving the mobile base."""
import math
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from pxr import Gf, Usd, UsdGeom


class ArmIK:
    def __init__(self, stage, tip, side, urdf):
        self.stage, self.tip, self.side = stage, tip, side
        self.names = [(side+'_' if side else '')+n for n in ['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll']]
        definitions = {j.get('name'): j for j in ET.parse(urdf).getroot().findall('joint')}
        self.low = np.array([float(definitions[n].find('limit').get('lower')) for n in self.names])
        self.high = np.array([float(definitions[n].find('limit').get('upper')) for n in self.names])
        self.axes = [np.array([float(x) for x in definitions[n].find('axis').get('xyz').split()]) for n in self.names]
        chain=[]; prim=tip
        while str(prim.GetPath())!='/World':
            chain.append(prim); prim=prim.GetParent()
        self.chain=list(reversed(chain))
        self.attrs=[]
        for name in self.names:
            move=next(p for p in self.chain if p.GetName()=='move' and p.GetParent().GetName()=='J_'+name)
            self.attrs.append(move.GetAttribute('xformOp:orient'))
        self.previous=None

    def solve(self, frame_index, joints, target, tool_direction=None):
        original=np.array([joints[n] for n in self.names])
        parts=[]
        for p in self.chain:
            idx=next((i for i,n in enumerate(self.names) if p.GetName()=='move' and p.GetParent().GetName()=='J_'+n),None)
            parts.append((idx,np.array(UsdGeom.Xformable(p).GetLocalTransformation(Usd.TimeCode(frame_index)))))
        def fk(q):
            total=np.eye(4)
            for idx,constant in parts:
                local=constant
                if idx is not None:
                    a=q[idx]; axis=self.axes[idx]; x,y,z=axis
                    skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
                    rot=np.eye(3)+math.sin(a)*skew+(1-math.cos(a))*(skew@skew)
                    local=np.eye(4);local[:3,:3]=rot.T
                total=local@total
            return total[3,:3],total[:3,:3].T
        _,orientation=fk(original)
        seed=np.clip(original if self.previous is None else self.previous,self.low+1e-7,self.high-1e-7)
        target=np.array(target)
        preferred=orientation[:,2] if tool_direction is None else np.asarray(tool_direction)
        def residual(q):
            pos,rot=fk(q)
            return np.r_[(pos-target)*100,(rot[:,2]-preferred)*.04,(q-seed)*.015,(q-original)*.0005]
        fit=least_squares(residual,seed,bounds=(np.maximum(self.low,seed-.35),np.minimum(self.high,seed+.35)),max_nfev=90,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        position,rot=fk(fit.x)
        error=float(np.linalg.norm(position-target))
        self.previous=fit.x
        for j,(name,attr) in enumerate(zip(self.names,self.attrs)):
            axis=self.axes[j]; q=fit.x[j]; attr.Set(Gf.Quatf(math.cos(q/2),Gf.Vec3f(*(axis*math.sin(q/2)))),frame_index)
            joints[name]=float(q)
        return position,error
