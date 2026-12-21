"""Build a measured cafe room layer; run with Isaac Sim python.sh."""
import json
from pathlib import Path
import math
import traceback
ROOT = Path(__file__).resolve().parents[1]
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
code = 0
try:
    import numpy as np
    from arm_ik import ArmIK
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdLux
    cfg = json.loads((ROOT / 'room/dimensions.json').read_text())
    # Distances are measured between the closest furniture edges, not centers.
    cfg['worktop']['center_y'] = cfg['desk']['front_y'] - cfg['clearances']['desk_to_worktop'] - cfg['worktop']['back_width']/2
    cfg['cloth_stand']['center_y'] = cfg['worktop']['center_y'] - cfg['worktop']['back_width']/2 - cfg['clearances']['worktop_to_cloth_stand'] - cfg['cloth_stand']['width']/2
    out = ROOT / 'room_scene.usda'
    if out.exists():
        raise FileExistsError(f'Preserve existing layer before rebuilding: {out}')
    stage = Usd.Stage.CreateNew(str(out))
    stage.GetRootLayer().subLayerPaths = ['source/xlerobot/xlerobot_cafe_scenario.usda']
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(2135)
    stage.SetTimeCodesPerSecond(24); stage.SetFramesPerSecond(24)
    stage.GetRootLayer().customLayerData = {'cameraSettings': {'boundCamera': '/World/OverviewCamera'}}
    stage.OverridePrim('/World/Environment').SetActive(False)
    env = '/World/MeasuredRoom'
    UsdGeom.Xform.Define(stage, env)
    mats = {}
    def material(name, color, rough=0.65, metallic=0, opacity=1):
        if name in mats: return mats[name]
        mat = UsdShade.Material.Define(stage, env + '/Materials/' + name)
        sh = UsdShade.Shader.Define(stage, str(mat.GetPath()) + '/Surface')
        sh.CreateIdAttr('UsdPreviewSurface')
        rgb = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055)**2.4 for v in color]
        sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(rough)
        sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
        sh.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(opacity)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
        mats[name] = mat
        return mat
    white = material('WarmWhite', (.86,.86,.84))
    legs = material('SilverLegs',(.72,.74,.74), .34, .35)
    black = material('BlackPlastic',(.065,.07,.075),.4)
    lavender = material('LavenderWorktop',(.53,.60,.80),.42)
    green = material('GreenCover',(.43,.76,.08),.6)
    cardboard = material('Cardboard',(.59,.43,.27))
    orange = material('AmberBag',(.78,.40,.10),.36,0,.72)
    paper = material('WhitePaper',(.94,.93,.88))
    blue = material('BluePanel',(.03,.39,.62))
    gray = material('WhiteboardGray',(.36,.39,.40))
    def bind(prim,mat): UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    def box(name, pos, size, mat, parent=env, rotation=0):
        cube = UsdGeom.Cube.Define(stage,parent+'/'+name)
        cube.CreateSizeAttr(1)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if rotation: xf.AddRotateZOp().Set(rotation)
        xf.AddScaleOp().Set(Gf.Vec3f(*size)); bind(cube.GetPrim(),mat)
        return cube
    def mesh(name,pts,faces,mat,parent=env):
        m=UsdGeom.Mesh.Define(stage,parent+'/'+name)
        m.CreatePointsAttr(pts); m.CreateFaceVertexCountsAttr([len(f) for f in faces]); m.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
        m.CreateSubdivisionSchemeAttr('none'); m.CreateDoubleSidedAttr(True); bind(m.GetPrim(),mat)
        return m
    def cylinder(name,pos,radius,height,mat,parent=env):
        c=UsdGeom.Cylinder.Define(stage,parent+'/'+name); c.CreateRadiusAttr(radius); c.CreateHeightAttr(height)
        c.CreateAxisAttr('Z'); UsdGeom.Xformable(c).AddTranslateOp().Set(Gf.Vec3d(*pos)); bind(c.GetPrim(),mat); return c
    def rod(name,a,b,r,mat,parent=env):
        a,b=np.array(a),np.array(b); c=cylinder(name,(a+b)/2,r,float(np.linalg.norm(b-a)),mat,parent)
        q=Gf.Rotation(Gf.Vec3d(0,0,1),Gf.Vec3d(*(b-a))).GetQuat()
        UsdGeom.Xformable(c).AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(q)
    def tabletop(name, x0,x1,y0,y1,h,mat):
        return box(name,((x0+x1)/2,(y0+y1)/2,h-.015),(x1-x0,y1-y0,.03),mat)

    # Architectural shell: open front, photo-derived positions.
    floor=mesh('HerringboneFloor',[(-3.10,-1.15,-.006),(.17,-1.15,-.006),(.17,3.72,-.006),(-3.10,3.72,-.006)],[[0,1,2,3]],white)
    fm=material('WoodFloor',(.7,.56,.38)); bind(floor.GetPrim(),fm)
    st=UsdGeom.PrimvarsAPI(floor).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex)
    st.Set([(0,0),(3.27,0),(3.27,4.87),(0,4.87)])
    reader=UsdShade.Shader.Define(stage,str(fm.GetPath())+'/UV'); reader.CreateIdAttr('UsdPrimvarReader_float2'); reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    tex=UsdShade.Shader.Define(stage,str(fm.GetPath())+'/Texture'); tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('source/lekiwi/textures/tex0.png'))
    tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
    tex.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat'); tex.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
    UsdShade.Shader(stage.GetPrimAtPath(str(fm.GetPath())+'/Surface')).GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb')
    box('BackWall',(-1.46,3.64,1.25),(3.35,.07,2.5),white)
    box('RightFrostedWall',(.16,1.22,1.25),(.07,4.80,2.5),white)
    box('BackSkirting',(-1.46,3.585,.055),(3.35,.025,.11),legs)
    box('RightSkirting',(.105,1.22,.055),(.025,4.80,.11),legs)
    for j in range(5):
        box('GlassSeam'+str(j),(.115,-.8+j*.9,1.2),(.004,.006,2.35),legs)
    # Two separate desks, with a visible join. Left desk kept clear for wiping.
    d=cfg['desk']; x0=d['left_x']; y0=d['front_y']; h=d['height']
    for k in range(2):
        a=x0+k*d['width_each']; b=a+d['width_each']; par=env+('/LeftDesk' if k==0 else '/RightDesk')
        UsdGeom.Xform.Define(stage,par)
        tabletop(f'Desk{k}Top',a+.002,b-.002,y0,y0+d['depth'],h,white).GetPrim().SetMetadata('documentation','Each desk 1.40 x 0.73 m; height estimated 0.72 m.')
        # White T legs, seen in IMG_9243/9247.
        for j,x in enumerate([a+.14,b-.14]):
            box(f'Desk{k}Post{j}',(x,y0+.365,.34),(.065,.085,.68),white)
            box(f'Desk{k}Foot{j}',(x,y0+.365,.045),(.08,.66,.055),white)
            box(f'Desk{k}Support{j}',(x,y0+.365,.65),(.07,.62,.045),legs)
        box(f'Desk{k}ModestyPanel',((a+b)/2,y0+.60,.44),(1.12,.025,.38),white)
        box(f'Desk{k}CableLid',((a+b)/2,y0+.50,h+.001),(.41,.12,.003),legs)
    # Trapezoidal station: narrow working edge faces the robot, wide edge faces wall.
    w=cfg['worktop']; rear=w['wall_x']; front=rear-w['depth']; cy=w['center_y']; z=w['height']
    ring=[(front,cy-w['front_width']/2),(rear,cy-w['back_width']/2),(rear,cy+w['back_width']/2),(front,cy+w['front_width']/2)]
    pts=[(x,y,zz) for zz in [z-.03,z] for x,y in ring]
    mesh('TrapezoidTop',pts,[[4,5,6,7],[3,2,1,0],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],lavender)
    for i,(x,y) in enumerate(ring): rod('WorkLeg'+str(i),(x+.03 if i in [0,3] else x-.06,y,.025),(x+.03 if i in [0,3] else x-.06,y,z-.03),.021,legs)
    # Green cover draped over a cardboard support, not a solid green cabinet.
    c=cfg['cloth_stand']; cx=c['wall_x']-c['depth']/2; cy=c['center_y']; cz=c['height']; left=cx-c['depth']/2; right=c['wall_x']; ya=cy-c['width']/2; yb=cy+c['width']/2
    box('ClothStandCardboard',(cx,cy,(cz-.018)/2),(c['depth']-.045,c['width']-.04,cz-.018),cardboard)
    tabletop('ClothStandTop',left,right,ya,yb,cz,cardboard)
    pts=[]
    for j in range(13):
        y=ya+(yb-ya)*j/12
        for i in range(19):
            x=left+(right-left)*i/18
            pts.append((x,y,cz+.002+.002*math.sin(i*1.8+j*.7)))
    faces=[]
    for j in range(12):
        for i in range(18):
            a=j*19+i; faces.append([a,a+1,a+20,a+19])
    mesh('GreenDrapedTop',pts,faces,green)
    for side,y in [('Near',ya),('Far',yb)]:
        mesh('GreenDrape'+side,[(left,y,cz+.002),(right,y,cz+.002),(right,y,0.025),(left,y,.025)],[[0,1,2,3]],green)
    # A plastic bag hangs from the tabletop: two taped contact patches, no rigid frame.
    mount=cfg['bag']['mounting']
    edge_a=np.array(ring[0]); edge_b=np.array(ring[1])
    fixed=[edge_a*(1-t)+edge_b*t for t in mount['fixed_edge_parameters']]
    tri=[fixed[0].tolist(),fixed[1].tolist(),mount['free_corner']]
    cfg['bag']['triangle_opening']=tri
    bz=w['height']+.002
    top_z=[bz,bz,bz-mount['free_corner_sag_m']]
    center=np.mean(np.array(tri),axis=0)
    pts=[]; levels=18
    for k in range(levels):
        t=k/(levels-1)
        for e in range(3):
            a=np.array(tri[e]); b=np.array(tri[(e+1)%3])
            for n in range(20):
                f=n/20; p=a*(1-f)+b*f
                taper=.32+.68*t
                # Fine uneven folds gather at the bottom of the hanging bag.
                p=center+(p-center)*taper
                p+=.008*math.sin(n*2.4+e*1.7+k*.35)*(1-t)
                rim_z=top_z[e]*(1-f)+top_z[(e+1)%3]*f
                pts.append((p[0],p[1],.025+(rim_z-.025)*t))
    faces=[]
    for k in range(levels-1):
        for n in range(60): faces.append([k*60+n,k*60+(n+1)%60,(k+1)*60+(n+1)%60,(k+1)*60+n])
    faces.append(list(range(59,-1,-1)))
    bag=mesh('TapedHanging75LBag',pts,faces,orange)
    bag.GetPrim().SetDocumentation('Plastic bag with triangular opening, fixed to tabletop by double-sided tape; static reference shape, no rigid rim or stand.')
    # The mouth is a narrow folded film seam, rather than cylindrical support bars.
    for i in range(3):
        a=np.array(tri[i]); b=np.array(tri[(i+1)%3]); inward=center-(a+b)/2
        inward=inward/np.linalg.norm(inward)*.005
        mesh('FoldedFilmLip'+str(i),[(*a,top_z[i]),(*b,top_z[(i+1)%3]),(*(b+inward),top_z[(i+1)%3]-.003),(*(a+inward),top_z[i]-.003)],[[0,1,2,3]],orange)
    tangent=(edge_b-edge_a)/np.linalg.norm(edge_b-edge_a)
    inward=np.array([-tangent[1],tangent[0]])
    tape_material=material('DoubleSidedTape',(.86,.83,.72),.45,0,.60)
    for i,point in enumerate(fixed):
        center_point=point+inward*.020
        tape_pts=[]
        for u,v in [(-1,-1),(1,-1),(1,1),(-1,1)]:
            q=center_point+tangent*u*mount['tape_width_m']/2+inward*v*mount['tape_length_m']/2
            tape_pts.append((q[0],q[1],bz+.001))
        mesh('TabletopTapePatch'+str(i),tape_pts,[[0,1,2,3]],tape_material)
    # Restore original stacking targets and tray, using the same station offset as animated objects.
    original_scene=json.loads((ROOT/'source/xlerobot/scene.json').read_text())
    stack_shift=np.array([front-1.45,w['center_y']-1.98,w['height']-.72])
    def import_environment_mesh(index,name,mat):
        data=original_scene['env'][index]; raw=data['p']
        pts=[(np.array([raw[i],-raw[i+2],raw[i+1]])+stack_shift).tolist() for i in range(0,len(raw),3)]
        faces=[data['i'][i:i+3] for i in range(0,len(data['i']),3)]
        return mesh(name,pts,faces,mat)
    tray_cfg=cfg['tray']
    tray_cx=front+tray_cfg['front_margin']+tray_cfg['depth']/2
    tray_cy=w['center_y']
    tray_x0=tray_cx-tray_cfg['depth']/2; tray_x1=tray_cx+tray_cfg['depth']/2
    tray_y0=tray_cy-tray_cfg['width']/2; tray_y1=tray_cy+tray_cfg['width']/2
    box('BlackTrayFloor',(tray_cx,tray_cy,z+.009),(tray_cfg['depth'],tray_cfg['width'],.018),black)
    for name,x in [('Front',tray_x0+.0025),('Back',tray_x1-.0025)]:
        box('BlackTrayRim'+name,(x,tray_cy,z+.020),(.005,tray_cfg['width'],.008),black)
    for name,y in [('Left',tray_y1-.0025),('Right',tray_y0+.0025)]:
        box('BlackTrayRim'+name,(tray_cx,y,z+.020),(tray_cfg['depth'],.005,.008),black)
    def tray_position(uv,height): return np.array([tray_cx+uv[0],tray_cy-uv[1],height])
    pickup_positions={n:tray_position(tray_cfg['source_'+n+'_uv'],h) for n,h in [('plate',z+.0233),('cup',z+.065),('trash',z+.044)]}
    # Hollow tapered cup meshes allow one cup to nest inside another.
    def cup_geometry():
        rings=[(.024,-.045),(.034,.045),(.0328,.045),(.0228,-.0435)]
        pts=[(radius*math.cos(k*2*math.pi/64),radius*math.sin(k*2*math.pi/64),z) for radius,z in rings for k in range(64)]
        faces=[]
        for j in range(3):
            for k in range(64): faces.append([j*64+k,j*64+(k+1)%64,(j+1)*64+(k+1)%64,(j+1)*64+k])
        faces += [list(range(63,-1,-1)),list(range(192,256))]
        return pts,faces
    cup_pts,cup_faces=cup_geometry()
    cup_target=np.array([front+tray_cfg['cup_stack_front_offset'],w['center_y']-tray_cfg['cup_stack_right_offset'],z+.045])
    cup_target_delta=cup_target-(np.array([1.6,1.73,.765])+stack_shift)
    cup_stack=mesh('CupStackTarget',cup_pts,cup_faces,paper)
    UsdGeom.Xformable(cup_stack).AddTranslateOp().Set(Gf.Vec3d(*cup_target))
    def paper_plate_geometry(radius):
        # Thin hollow dish: shallow floor, raised rim and separate underside.
        profile=[(.052,-.0045),(.065,.0025),(.075,.0075),(.075,.0067),(.065,.0017),(.052,-.0053)]
        pts=[(r*radius/.075*math.cos(k*2*math.pi/64),r*radius/.075*math.sin(k*2*math.pi/64),zz) for r,zz in profile for k in range(64)]
        faces=[]
        for j in range(len(profile)-1):
            for k in range(64): faces.append([j*64+k,j*64+(k+1)%64,(j+1)*64+(k+1)%64,(j+1)*64+k])
        faces += [list(range(64)),list(range(383,319,-1))]
        return pts,faces
    plate_xy=np.array([front+tray_cfg['plate_stack_front_offset'],w['center_y']+tray_cfg['plate_stack_left_offset']])
    plate_targets=[]
    plate_step=cfg['paper_plate']['stack_step_m']
    for i in range(2):
        points,faces=paper_plate_geometry(.085)
        target_plate=mesh('PlateStackTarget'+str(i),points,faces,paper)
        UsdGeom.Xformable(target_plate).AddTranslateOp().Set(Gf.Vec3d(*plate_xy,z+.0053+i*plate_step))
        plate_targets.append(target_plate)
    plate_final_center=np.r_[plate_xy,z+.0053+2*plate_step]
    plate_target_delta=plate_final_center-(np.array([1.6,2.2,.752])+stack_shift)
    points,faces=paper_plate_geometry(.075)
    dynamic_plate=UsdGeom.Mesh(stage.GetPrimAtPath('/World/Objects/plate'))
    dynamic_plate.CreatePointsAttr(points);dynamic_plate.CreateFaceVertexCountsAttr([len(f) for f in faces]);dynamic_plate.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
    dynamic_plate.GetNormalsAttr().Block();dynamic_plate.CreateSubdivisionSchemeAttr('none');dynamic_plate.CreateDoubleSidedAttr(True)
    dynamic_plate.CreateExtentAttr([(-.075,-.075,-.0053),(.075,.075,.0075)])
    dynamic_cup=UsdGeom.Mesh(stage.GetPrimAtPath('/World/Objects/cup'))
    dynamic_cup.CreatePointsAttr(cup_pts)
    dynamic_cup.CreateFaceVertexCountsAttr([len(f) for f in cup_faces])
    dynamic_cup.CreateFaceVertexIndicesAttr([v for f in cup_faces for v in f])
    dynamic_cup.GetNormalsAttr().Block(); dynamic_cup.CreateSubdivisionSchemeAttr('none'); dynamic_cup.CreateDoubleSidedAttr(True)
    dynamic_cup.CreateExtentAttr([(-.034,-.034,-.045),(.034,.034,.045)])
    # Retarget all base, object and gripper positions using station translations.
    # Joint rotations are preserved: task-space station offsets remain consistent.
    source=json.loads((ROOT/'source/xlerobot/anim.json').read_text())
    frames=source['frames']; old=json.loads(json.dumps(frames))
    dc=np.array([c['wall_x']-c['depth']/2-1.75, c['center_y']-.65,0.])
    dd=np.array([d['left_x']+d['width_each']/2+1.33, d['front_y']-2.81, d['height']-.72])
    dw=np.array([front-1.45,w['center_y']-1.98,w['height']-.72])
    # After release, the paper falls inward into the hanging bag opening.
    old_drop=np.array([1.5,1.555,.52])+dw
    drop_shift=np.array([center[0]-old_drop[0],center[1]-old_drop[1],0.])
    home=np.array([-1.50,.10,0.])
    ranges={}
    for i,f in enumerate(frames): ranges.setdefault(f['ti'],[i,i])[1]=i
    anchors={0:(home,dc),1:(dc,dc),2:(dc,dd),3:(dd,dd),4:(dd,dc),5:(dc,dc),6:(dc,dw),7:(dw,dw),8:(dw,home)}
    cloth_sc=UsdGeom.Xformable(stage.GetPrimAtPath('/World/Objects/cloth'))
    cloth_sc.AddScaleOp().Set(Gf.Vec3f(cfg['cloth']['folded_width']/.12,cfg['cloth']['folded_depth']/.10,cfg['cloth']['folded_thickness']/.025))
    # Blue cloth keeps mesh shape and original orientation, with layered hems added below.
    clothmat=material('PaleBlueMicrofiber',(.53,.69,.79),.95)
    bind(stage.GetPrimAtPath('/World/Objects/cloth'),clothmat)
    for name in ['plate','cup','trash']:
        if name!='trash': bind(stage.GetPrimAtPath('/World/Objects/'+name),paper)
    layout_start={n:pickup_positions[n]-(np.array([old[0]['o'][n][0],-old[0]['o'][n][2],old[0]['o'][n][1]])+dw) for n in pickup_positions}
    layout_end={'cup':cup_target_delta,'plate':plate_target_delta}
    trash_prim=stage.GetPrimAtPath('/World/Objects/trash')
    bind(trash_prim, material('CrumpledBeigePaper',(.72,.65,.49),.98))
    UsdGeom.Xformable(trash_prim).AddScaleOp().Set(Gf.Vec3f(*cfg['trash']['mesh_scale']))
    # Keep the original low-poly crumple geometry; use face normals for paper creases.
    trash_mesh=UsdGeom.Mesh(trash_prim)
    trash_mesh.GetSubdivisionSchemeAttr().Set('none')
    translations={n:stage.GetPrimAtPath('/World/Objects/'+n).GetAttribute('xformOp:translate') for n in ['cloth','plate','cup','trash']}
    robot=stage.GetPrimAtPath('/World/Robot').GetAttribute('xformOp:translate')
    tip_nodes=[next(p for p in stage.Traverse() if p.GetName()==n) for n in ['right_gripper_frame_link','left_gripper_frame_link']]
    errors=[]; ik_errors=[]; return_angles={}
    urdf=str(ROOT/'models/xlerobot_6dof/xlerobot_6dof.urdf')
    solvers=[ArmIK(stage,tip_nodes[j],side,urdf) for j,side in enumerate(['right','left'])]
    # Explicit samples keep IK overrides local to their frames, including originally constant joints.
    for solver in solvers:
        for i,original_frame in enumerate(old):
            for j,(name,attr) in enumerate(zip(solver.names,solver.attrs)):
                q=original_frame['j'][name];axis=solver.axes[j]
                attr.Set(Gf.Quatf(math.cos(q/2),Gf.Vec3f(*(axis*math.sin(q/2)))),i)
    def three_to_usd(p): return np.array([p[0],-p[2],p[1]])
    def usd_to_three(p): return [float(p[0]),float(p[2]),float(-p[1])]
    cine=UsdGeom.Camera(stage.GetPrimAtPath('/World/CineCamera'))
    cine.GetFocalLengthAttr().Set(19.0)
    cam_attr=cine.GetPrim().GetAttribute('xformOp:transform')
    def camera_matrix(eye,target):
        return Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse()
    for i,(f,orig) in enumerate(zip(frames,old)):
        ti=f['ti']; a,b=ranges[ti]; u=(i-a)/max(1,b-a); u=u*u*(3-2*u)
        da,db=anchors[ti]; delta=da*(1-u)+db*u
        # Approach the new paper location before pickup, then return for disposal.
        def smooth(a,b,t):
            v=max(0.,min(1.,(t-a)/(b-a))); return v*v*(3-2*v)
        # Preserve the base placement; retarget the arms to the separated object positions.
        oldbase=np.array([orig['b'][0],-orig['b'][1],0]); base=oldbase+delta; base[2]=0
        f['b']=[float(base[0]),float(-base[1]),orig['b'][2]]
        robot.Set(Gf.Vec3d(*base),i)
        # Original objects remain on their station until a task handles them.
        for name,attr in translations.items():
            shift=dc if name=='cloth' else dw
            if name=='cloth' and 2 <= ti <= 4: shift=delta
            if name=='cloth' and ti==3: shift=dd
            pos=three_to_usd(orig['o'][name][:3])+shift
            if name=='trash':
                pos=pos+layout_start[name]*(1-smooth(1600,1634,i))+drop_shift*smooth(1634,1641,i)
            elif name in layout_end:
                u=smooth(1720,1768,i) if name=='cup' else smooth(1835,1875,i)
                pos=pos+layout_start[name]*(1-u)+layout_end[name]*u
            attr.Set(Gf.Vec3d(*pos),i); f['o'][name][:3]=usd_to_three(pos)
        for j in range(2): f['tip'][j*3:j*3+3]=usd_to_three(three_to_usd(orig['tip'][j*3:j*3+3])+np.array([delta[0],delta[1],0]))
        shifts=[np.zeros(3),np.zeros(3)]
        shifts[0]+=layout_start['trash']*smooth(1553,1580,i)*(1-smooth(1600,1634,i))
        uc=smooth(1720,1768,i)
        shifts[0]+=(layout_start['cup']*(1-uc)+layout_end['cup']*uc)*smooth(1686,1715,i)*(1-smooth(1772,1810,i))
        up=smooth(1835,1875,i)
        plate_grasp_blend=smooth(1811,1830,i)*(1-smooth(1877,1898,i))
        under_rim=np.array(cfg['paper_plate']['grasp_offset_from_center_m'])-np.array([0,0,.015])
        shifts[1]+=(layout_start['plate']*(1-up)+layout_end['plate']*up+under_rim)*plate_grasp_blend
        for j,shift in enumerate(shifts):
            returning=(j==0 and 1772<=i<=1810) or (j==1 and 1877<=i<=1898)
            if returning:
                begin,end=(1771,1810) if j==0 else (1876,1898)
                blend=smooth(begin,end,i); solver=solvers[j]
                q=return_angles[j]*(1-blend)+np.array([orig['j'][n] for n in solver.names])*blend
                for k,(name,attr) in enumerate(zip(solver.names,solver.attrs)):
                    attr.Set(Gf.Quatf(math.cos(q[k]/2),Gf.Vec3f(*(solver.axes[k]*math.sin(q[k]/2)))),i)
                    f['j'][name]=float(q[k])
                cache=UsdGeom.XformCache(Usd.TimeCode(i))
                f['tip'][j*3:j*3+3]=usd_to_three(np.array(cache.GetLocalToWorldTransform(tip_nodes[j]).ExtractTranslation()))
            elif np.linalg.norm(shift)>1e-7:
                cache=UsdGeom.XformCache(Usd.TimeCode(i))
                target=np.array(cache.GetLocalToWorldTransform(tip_nodes[j]).ExtractTranslation())+shift
                direction=np.array([1.,0,0]) if j==1 and 1830<=i<=1876 else None
                actual,error=solvers[j].solve(i,f['j'],target,tool_direction=direction)
                ik_errors.append({'frame':i,'side':solvers[j].side,'error_mm':error*1000})
                f['tip'][j*3:j*3+3]=usd_to_three(actual)
            else:
                solvers[j].previous=None
            if (j==0 and i==1771) or (j==1 and i==1876):
                return_angles[j]=np.array([f['j'][n] for n in solvers[j].names])
        if ti==3:
            eye=base+np.array([1.05,-1.15,1.65]); target=base+np.array([0,.23,.74])
        else:
            eye=base+np.array([-1.20,-1.15,1.65]); target=base+np.array([.24,.12,.76])
        cam_attr.Set(camera_matrix(eye,target),i)
        cache=UsdGeom.XformCache(Usd.TimeCode(i))
        for j,p in enumerate(tip_nodes):
            actual=np.array(cache.GetLocalToWorldTransform(p).ExtractTranslation()); expected=three_to_usd(f['tip'][j*3:j*3+3])
            errors.append(float(np.linalg.norm(actual-expected)))
    # Relocate stain with the left desk.
    stain=stage.GetPrimAtPath('/World/Objects/stain').GetAttribute('xformOp:translate'); stain.Set(Gf.Vec3d(*(three_to_usd([-1.2,.721,-2.9])+dd)))
    # White backing sheet is visible only around the base, leaving cardboard front exposed.
    mesh('WhiteFloorBackdrop',[(left-.035,ya-.035,.002),(right+.01,ya-.035,.002),(right+.01,yb+.035,.002),(left-.035,yb+.035,.002)],[[0,1,2,3]],paper)
    # Only side and top covers are green; front stays brown as in the photos.
    overview=UsdGeom.Camera(stage.GetPrimAtPath('/World/OverviewCamera'))
    overview.GetFocalLengthAttr().Set(17)
    overview.GetPrim().GetAttribute('xformOp:transform').Set(camera_matrix([-4.1,-2.65,2.70],[-1.05,1.85,.76]))
    # Lighting in the photos is broad overhead office lighting.
    stage.OverridePrim('/World/Sun').SetActive(False)
    sky=UsdLux.DomeLight(stage.GetPrimAtPath('/World/Sky')); sky.GetIntensityAttr().Set(500)
    area=UsdLux.RectLight.Define(stage,'/World/OfficeCeilingLight'); area.CreateIntensityAttr(750); area.CreateWidthAttr(3); area.CreateHeightAttr(3)
    UsdGeom.Xformable(area).AddTranslateOp().Set(Gf.Vec3d(-1.5,1.5,3.2))
    # Original shader material bindings remain on the robot; all new meshes have explicit materials.
    stage.GetRootLayer().Save()
    export=ROOT/'source/room'; export.mkdir(exist_ok=True)
    (export/'anim.json').write_text(json.dumps(source,ensure_ascii=False))
    (export/'scene.json').write_text((ROOT/'source/xlerobot/scene.json').read_text())
    # Verify the final USD geometry extents, including the wide rear trapezoid edge.
    bounds=UsdGeom.BBoxCache(Usd.TimeCode(0),[UsdGeom.Tokens.default_])
    def y_extent(path):
        b=bounds.ComputeWorldBound(stage.GetPrimAtPath(env+'/'+path)).ComputeAlignedRange()
        return float(b.GetMin()[1]),float(b.GetMax()[1])
    desk_bounds=y_extent('Desk0Top'); work_bounds=y_extent('TrapezoidTop'); cloth_bounds=y_extent('ClothStandTop')
    gaps={'desk_to_worktop':desk_bounds[0]-work_bounds[1], 'worktop_to_cloth_stand':work_bounds[0]-cloth_bounds[1]}
    for name,value in gaps.items():
        assert abs(value-cfg['clearances'][name])<1e-5, (name,value)
    # Check final stacking alignment against the actual original targets.
    cup_final=np.array(translations['cup'].Get(1898))
    plate_final=np.array(translations['plate'].Get(1898))
    plate_bounds=bounds.ComputeWorldBound(plate_targets[-1].GetPrim()).ComputeAlignedRange()
    plate_target_center=np.r_[plate_xy,z+.0053+plate_step]
    stack_validation={
        'cup_xy_error_m':float(np.linalg.norm(cup_final[:2]-cup_target[:2])),
        'cup_rim_above_existing_m':float(cup_final[2]-cup_target[2]),
        'plate_xy_error_m':float(np.linalg.norm(plate_final[:2]-plate_target_center[:2])),
        'paper_plate_stack_step_m':float(plate_final[2]-plate_target_center[2]),
        'plate_rim_above_existing_m':float(plate_final[2]+.0075-plate_bounds.GetMax()[2]),
        'existing_cups':1,'existing_plates':2
    }
    assert stack_validation['cup_xy_error_m']<1e-5,stack_validation
    assert stack_validation['plate_xy_error_m']<1e-5,stack_validation
    assert 0<stack_validation['cup_rim_above_existing_m']<.09,stack_validation
    assert abs(stack_validation['paper_plate_stack_step_m']-plate_step)<1e-5,stack_validation
    assert 0<stack_validation['plate_rim_above_existing_m']<.01,stack_validation
    assert abs(plate_xy[0]-(front+rear)/2)<1e-8 and abs(cup_target[0]-(front+rear)/2)<1e-8
    # Validate world-space initial footprints, excluding intended vertical stacks.
    footprints={}
    objects={'plate':'/World/Objects/plate','cup':'/World/Objects/cup','trash':'/World/Objects/trash','cup_stack':env+'/CupStackTarget','plate_stack':str(plate_targets[-1].GetPath())}
    for name,path in objects.items():
        b=bounds.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
        footprints[name]=(np.array(b.GetMin())[:2],np.array(b.GetMax())[:2])
    minimum_clearance=1e9
    keys=list(footprints)
    for k,name in enumerate(keys):
        amin,amax=footprints[name]
        if name in pickup_positions:
            assert amin[0]>=tray_x0+.0024 and amax[0]<=tray_x1-.0024,(name,'outside tray x',amin,amax)
            assert amin[1]>=tray_y0+.0024 and amax[1]<=tray_y1-.0024,(name,'outside tray y',amin,amax)
        for other in keys[k+1:]:
            bmin,bmax=footprints[other]
            separation=np.maximum(amin-bmax,bmin-amax)
            assert np.any(separation>0),(name,other,'overlap')
            minimum_clearance=min(minimum_clearance,float(np.linalg.norm(np.maximum(separation,0))))
    for name in ['plate','cup','trash']:
        low,high=footprints[name]
        assert (low[0]>tray_cx if name!='trash' else high[0]<tray_cx),(name,'crosses horizontal centerline')
        assert (low[1]>tray_cy if name=='plate' else high[1]<tray_cy),(name,'crosses vertical centerline')
    for name,uv in [('plate',tray_cfg['source_plate_uv']),('cup',tray_cfg['source_cup_uv']),('trash',tray_cfg['source_trash_uv'])]:
        assert (uv[0]>0 if name!='trash' else uv[0]<0),(name,uv)
        assert (uv[1]<0 if name=='plate' else uv[1]>0),(name,uv)
    layout_validation={'tray_width_m':tray_y1-tray_y0,'tray_depth_m':tray_x1-tray_x0,'initial_objects_inside_tray':True,'initial_objects_and_stacks_overlap':False,'minimum_xy_clearance_m':minimum_clearance,'quadrants_from_robot_view':{'plate':'upper-left','cup':'upper-right','trash':'lower-right'},'initial_footprints_m':{k:[v[0].tolist(),v[1].tolist()] for k,v in footprints.items()}}
    worst_ik=max(ik_errors,key=lambda e:e['error_mm'])
    print('IK_WORST',worst_ik,flush=True)
    assert worst_ik['error_mm']<2.0,worst_ik
    contact_frame=1835
    contact_cache=UsdGeom.XformCache(Usd.TimeCode(contact_frame))
    tip_matrix=contact_cache.GetLocalToWorldTransform(tip_nodes[1])
    contact_offset=np.array(tip_matrix.ExtractTranslation())-np.array(translations['plate'].Get(contact_frame))
    underside_z=.0017+(.070-.065)/(.075-.065)*(.0067-.0017)
    axis=np.array(tip_matrix)[2,:3]
    grasp_validation={'method':'support disposable paper plate under front rim','tip_relative_to_plate_m':contact_offset.tolist(),'under_rim_clearance_m':float(underside_z-contact_offset[2]),'tool_axis_angle_to_horizontal_deg':float(math.degrees(math.acos(np.clip(axis[0],-1,1)))),'plate_wall_thickness_m':cfg['paper_plate']['wall_thickness_m'],'stack_x_midline_m':float((front+rear)/2)}
    assert grasp_validation['under_rim_clearance_m']>0,grasp_validation
    report={'grasp_validation':grasp_validation,'layout_validation':layout_validation,'ik_validation':{'frames_solved':len(ik_errors),'worst':worst_ik},'bag_attachment':{'fixed_points_on_tabletop':[[*p.tolist(),bz] for p in fixed], 'tabletop_height_m':w['height'], 'rigid_support_frame':False, 'mounting':'double-sided tape'},'stack_validation':stack_validation,'verified_edge_gaps_m':gaps,'output':str(out),'frame_count':len(frames),'tip_max_error_mm':max(errors)*1000,'config':cfg,
            'retarget_offsets_m':{'desk':dd.tolist(),'cloth':dc.tolist(),'worktop':dw.tolist()},
            'motion':'Original animation with arm IK for relocated objects; no contact physics.',
            'note':'Unmeasured distances, table height and fabric shape are estimated, not recovered metric photogrammetry.'}
    (ROOT/'room/build_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    assert max(errors)<.001, report
    print('ROOM_BUILD_DONE',str(out),'max_tip_error_mm',max(errors)*1000,flush=True)
except BaseException:
    traceback.print_exc(); code=1
finally:
    app.close()
if code: raise SystemExit(code)
