"""Own-source terrain erosion for local XY heightfields. Distances are local units."""
import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty

def smooth(a):
    t=np.clip(a,0,1)
    return t*t*(3-2*t)

def average(h,n=1):
    for _ in range(n):
        v=np.pad(h,1,mode='edge')
        h=.4*h+.15*(v[:-2,1:-1]+v[2:,1:-1]+v[1:-1,:-2]+v[1:-1,2:])
    return h

def drainage(h,distances):
    """Split runoff between downhill neighbours, favouring steeper paths."""
    routes=[]
    total=np.zeros_like(h)
    steep=np.zeros_like(h)
    for j in (-1,0,1):
        for i in (-1,0,1):
            if not (j or i):continue
            slope=np.maximum(0,(h-np.roll(h,(j,i),(0,1)))/distances[j,i])
            if j:slope[0 if j>0 else -1,:]=0
            if i:slope[:,0 if i>0 else -1]=0
            steep=np.maximum(steep,slope)
            w=slope**4
            routes.append((w,(-j,-i)))
            total+=w
    routes=[(w/np.maximum(total,1e-14),offset) for w,offset in routes]
    q=np.ones_like(h)
    for _ in range(24):
        q=1+.964*sum(np.roll(q*w,offset,(0,1)) for w,offset in routes)
    return q,steep

def bedrock(shape,seed):
    """Correlated relief and relative resistance in the undeformed grid."""
    rng=np.random.default_rng(seed)
    y,x=np.indices(shape,dtype='f')
    def field(period):
        u,v=x/period,y/period
        a,b=u.astype(int),v.astype(int)
        s,t=smooth(u-a),smooth(v-b)
        values=rng.uniform(-1,1,(b.max()+2,a.max()+2)).astype('f')
        return (1-t)*((1-s)*values[b,a]+s*values[b,a+1])+t*((1-s)*values[b+1,a]+s*values[b+1,a+1])
    return field(12)*.75+field(5)*.51+field(2.4)*.26

def pass_cut(h,x,y,iterations,scale,mask):
    # Recompute the watershed after each incision. Soften broad valleys
    # more than fine tributaries. The unmasked boundary stays at its datum.
    z=h.copy()
    # Include skew and changing spacing in the routing metric.
    distances={}
    for j in (-1,0,1):
        for i in (-1,0,1):
            if i or j:
                dx=x-np.roll(x,(j,i),(0,1))
                dy=y-np.roll(y,(j,i),(0,1))
                distances[j,i]=np.maximum(np.hypot(dx,dy),1e-6)
    cell=np.sqrt(abs(np.gradient(x,axis=1)*np.gradient(y,axis=0)))
    host=bedrock(z.shape,537+scale)
    for _ in range(iterations):
        area,grade=drainage(z+.84*cell*host,distances)
        power=np.log1p(np.maximum(0,area-2)/5.)
        banks=average(power,3 if scale>1 else 1)
        erode=np.minimum(banks*.56+power*.18,2.1)*np.minimum(.12+grade,1.25)
        erode*=smooth(grade/.19)*np.clip(.65-.54*host,.21,1.3)
        relaxation=np.clip(z-average(z),-.17*cell,.17*cell)
        z-=(np.minimum(.55*cell,erode*.31*cell)+.34*relaxation)*mask
    return average(z-h,1)*mask

def network(h,x,y,mask,steps,bend,asym,gravity,inside=None):
    """Choose one downhill receiver per cell, then collect all upstream runoff."""
    rows,cols=h.shape
    cell=np.sqrt(abs(np.gradient(x,axis=1)*np.gradient(y,axis=0)))
    local=average(h,3)
    # Valley floors have lower transport cost. Vary resistance at two scales.
    noise=bedrock(h.shape,934)+.44*bedrock(h.shape,254)
    valley=(average(local,44)-local)/np.maximum(.01,cell)
    preference=np.clip(.22*valley-1.08*noise,-1.55,1.55)
    # Deflect the route around resistant spurs, without admitting uphill edges.
    gy,gx=np.gradient(local)
    norm=np.maximum(.001,np.hypot(gy,gx))
    cross_r,cross_c=-gx/norm,gy/norm
    steer=np.tanh(1.7*bedrock(h.shape,7235)+.46*bedrock(h.shape,826))
    if bend:
        preference+=bend*.69*bedrock(h.shape,162)
    # Recover the physical fall line on the skew, unevenly spaced ridge.
    dy=np.gradient(local,axis=0)/np.gradient(y,axis=0)
    dx=(np.gradient(local,axis=1)-dy*np.gradient(y,axis=1))/np.gradient(x,axis=1)
    grade_m=np.hypot(dx,dy)
    angle=np.degrees(np.arctan(grade_m))
    lock=gravity*smooth((angle-31)/30)
    preference*=1-.65*lock
    routes=[]
    for j in (-1,0,1):
        for i in (-1,0,1):
            if not (j or i):continue
            def neighbour(a):return np.roll(a,(j,i),(0,1))
            length=np.hypot(x-neighbour(x),y-neighbour(y))
            drop=h-neighbour(h)
            ok=drop>0
            if inside is not None:ok &= inside & neighbour(inside)
            if j:ok[0 if j>0 else -1,:]=False
            if i:ok[:,0 if i>0 else -1]=False
            slope=drop/np.maximum(length,1e-6)
            benefit=drop/np.maximum(cell,.001)-.43*length/np.maximum(cell,.001)+.25*np.clip(slope,0,2)+.55
            lateral=-(j*cross_r+i*cross_c)/np.hypot(j,i)
            if gravity or bend:
                align=((x-neighbour(x))*dx+(y-neighbour(y))*dy)/np.maximum(.00001,length*grade_m)
                lateral=((x-neighbour(x))*dy-(y-neighbour(y))*dx)/np.maximum(.00001,length*grade_m)
                benefit=benefit*(1-.88*lock)+lock*4.5*np.clip(align,-1,1)
            if bend:benefit-=bend*1.23*(lateral-.75*steer*(1-.94*lock))**2
            routes.append((j,i,np.where(ok,benefit,-np.inf).astype('f')))
    # Score downstream corridors to steer smaller catchments into shared outlets.
    potential=np.zeros_like(h)
    receiver=np.full(h.shape,-1,'i')
    ids=np.arange(h.size,dtype='i').reshape(h.shape)
    discount=.923*(1-.39*lock) if gravity else .923
    for it in range(26):
        best=np.full_like(h,-np.inf)
        for j,i,benefit in routes:
            score=benefit+np.roll(potential,(j,i),(0,1))
            if it==25:
                hit=score>best
                receiver[hit]=ids[hit]-j*cols-i
            np.maximum(best,score,out=best)
        potential=(discount*np.maximum(0,best)+preference).astype('f')
    out=receiver.ravel()
    valid=out>=0
    assert np.all(h.ravel()[valid]>h.ravel()[out[valid]])
    area=(cell**2).ravel().copy()
    if inside is not None:area[~inside.ravel()]=0
    total=area.sum(dtype=float)
    upstream=np.bincount(out[valid],minlength=h.size)
    front=np.flatnonzero(upstream==0)
    while front.size:
        front=front[out[front]>=0]
        dest=out[front]
        np.add.at(area,dest,area[front])
        np.add.at(upstream,dest,-1)
        front=np.unique(dest[upstream[dest]==0])
    assert not upstream.any() and np.isclose(area[~valid].sum(dtype=float),total,rtol=1.e-4)
    flow=area.reshape(h.shape)/np.median(cell**2)
    # Widen large channels over a sequence of nested, rounded cross sections.
    def spread(src,n):
        result=src.copy()
        for _ in range(n):
            pad=np.pad(result,1,mode='edge')
            result=np.maximum(result,.81*np.maximum.reduce([pad[1:-1,:-2],pad[1:-1,2:],pad[2:,1:-1],pad[:-2,1:-1]]))
        return result
    grade=np.hypot(np.gradient(h,axis=0),np.gradient(h,axis=1))/np.maximum(cell,.001)
    power=np.log1p(flow)
    bank=np.maximum(0,power-4.18)**1.16
    branch=np.clip((power-2.25)*.55,0,1.6)
    size=cell*min(1.65,(steps/9)**.66)*smooth(grade/.32)
    main=-size*average(spread(bank,8),4)*1.55
    small=-size*average(.48*spread(branch,1)+.52*branch,1)*1.48
    if asym:
        # Bank resistance changes along each run. Carry the valley outward
        # faster across weaker ground and leave a steep lip on the other side.
        bias=np.tanh(2.4*bedrock(h.shape,763)+.84*steer)
        def widen(source,n):
            v=source.copy()
            neighbours=[]
            for j in (-1,0,1):
                for i in (-1,0,1):
                    if not (j or i):continue
                    lateral=(j*cross_r+i*cross_c)/np.hypot(j,i)
                    rate=np.exp(-np.hypot(j,i)*(.30+.211*bias*lateral))
                    neighbours.append((j,i,rate))
            for _ in range(n):
                u=v.copy()
                for j,i,rate in neighbours:
                    shifted=np.roll(v,(j,i),(0,1))*rate
                    if j:shifted[0 if j>0 else -1,:]=0
                    if i:shifted[:,0 if i>0 else -1]=0
                    np.maximum(u,shifted,out=u)
                v=u
            return v
        main=(1-asym)*main-asym*size*average(widen(bank,10),2)*1.41
        small=(1-asym)*small-asym*size*average(.37*widen(branch,3)+.63*branch,1)*1.28
    feeders=valid & (flow.ravel()>26) & (mask.ravel()>.45)
    count=np.bincount(out[feeders],minlength=h.size)
    print('Drainage joins',np.count_nonzero(count>=2),'maximum upstream cells',int(flow.max()),flush=True)
    # Spread large catchments further across the banks, retaining their
    # centre depth. Each source carries its own width into the envelope.
    # Circular distance shells. Horizontal maxima can be reused across radii.
    strips=[bank]
    for n in range(1,16):
        pad=np.pad(strips[-1],((0,0),(1,1)))
        strips.append(np.maximum.reduce([pad[:,i:i+cols] for i in range(3)]))
    envelope=bank.copy()
    for n in range(1,16):
        v=strips[n].copy()
        for d in range(1,n+1):
            line=strips[int(np.sqrt(n*n-d*d))]
            np.maximum(v[d:],line[:-d],out=v[d:])
            np.maximum(v[:-d],line[d:],out=v[:-d])
        radius=2.7+6.6*smooth((v**(1/1.16)+4.18-4.9)/4.3)
        envelope=np.maximum(envelope,v*np.exp(-1.35*(n/radius)**1.55))
    wider=-size*average(envelope,4)*1.23
    extra=np.minimum(0,wider-main)*.85
    # Physical catchment area determines the width of the major trunks.
    # Combine overlapping cross sections by maximum to avoid pits at joins.
    trough=np.zeros_like(h)
    unit=max(.001,float(np.ptp(x))/5000)
    low=1-smooth(((h-h.min())/max(.001,float(np.ptp(h)))-.13)/.60)
    mass=smooth((np.log1p(area.reshape(h.shape)/unit**2)-11.67)/2.32)
    rr,cc=np.where((mass>.01)&(low>.01))
    for r,c in zip(rr,cc):
        a=mass[r,c]
        b=low[r,c]
        radius=unit*(48+108*a)*(.56+.58*b)
        reach=int(np.ceil(radius/max(.001,float(cell[r,c]))))+2
        q=np.s_[max(0,r-reach):r+reach+1,max(0,c-reach):c+reach+1]
        d=np.hypot(x[q]-x[r,c],y[q]-y[r,c])/radius
        profile=smooth((1-d)/.79)*a*b
        np.maximum(trough[q],profile,out=trough[q])
    return main,small,flow,extra,average(trough,5)

def solve(z,x,y,steps,mask,bend,asym,gravity):
    nr,nc=z.shape
    if np.ptp(z)==0:return tuple(np.zeros_like(z) for _ in range(6)),np.zeros_like(z),np.zeros_like(z)
    if min(nr,nc)<17:raise ValueError('Use at least 17 by 17 vertices')
    rr,cc=np.indices(z.shape,dtype='f')
    fade=smooth(np.minimum.reduce((rr,cc,nr-1-rr,nc-1-cc))/6)
    mask=mask*fade
    skip=4
    r=np.rint(np.linspace(0,nr-1,1+round((nr-1)/skip))).astype(int)
    c=np.rint(np.linspace(0,nc-1,1+round((nc-1)/skip))).astype(int)
    small=average(z,4)[np.ix_(r,c)]
    wide=pass_cut(small,x[np.ix_(r,c)],y[np.ix_(r,c)],steps,skip,mask[np.ix_(r,c)])
    along=np.array([np.interp(np.arange(nc),c,row) for row in wide])
    broad=average(np.array([np.interp(np.arange(nr),r,col) for col in along.T]).T,5)*mask
    fine=pass_cut(z+broad,x,y,steps,1,mask)
    # Preserve the previous two passes as exact independent shape keys.
    r=np.arange(0,nr,2)
    c=np.arange(0,nc,2)
    window=np.ix_(r,c)
    field=(z+.42*broad)[window].astype('f')
    xx,yy=x[window],y[window]
    if gravity or bend:
        # Route across an orthogonal working grid, then return to the
        # original columns. Hold the exterior flat and exclude it from rain.
        spacing=float(np.median(np.diff(xx[0])))
        count=max(9,min(2*len(r),1+round(float(np.ptp(yy))/spacing)))
        levels=np.linspace(yy.min(),yy.max(),count,dtype='f')
        def resample(data):
            return np.array([np.interp(levels,v,col) for v,col in zip(yy.T,data.T)],dtype='f').T
        gy,gx=np.meshgrid(levels,xx[0],indexing='ij')
        inside=(gy>=yy[0])&(gy<=yy[-1])
        def restore(grid):
            return np.array([np.interp(v,levels,col) for v,col in zip(yy.T,grid.T)],dtype='f').T
        results=network(resample(field),gx,gy,resample(mask[window]),steps,bend,asym,gravity,inside)
        main,twigs,flow,extra,trough=map(restore,results)
    else:
        main,twigs,flow,extra,trough=network(field,xx,yy,mask[window],steps,bend,asym,gravity)
    taper=average(mask,16)*smooth(average(mask,6)/.19)*(mask>0)
    def full(a):
        u=np.array([np.interp(np.arange(nc),c,row) for row in a])
        return average(np.array([np.interp(np.arange(nr),r,col) for col in u.T]).T,2)*taper
    main,twigs=full(main),full(twigs)
    paths=full(np.clip((np.log1p(flow)-2.)/5,0,1))
    # Faceted spalls follow the channel margins. Narrow plane intersections
    # break the soft, inflated look of a uniformly rounded cross section.
    cell=np.sqrt(abs(np.gradient(x,axis=1)*np.gradient(y,axis=0)))
    edge=np.clip(np.hypot(*np.gradient(main+.7*twigs))/np.maximum(.001,cell)*2.1,0,1)
    # Oblique fracture sets. Draw irregular planar chips from intersections
    # rather than rounding both sides of each incised bank.
    fabric=bedrock(z.shape,475)
    def plane(u,v,seed):
        rng=np.random.default_rng(seed)
        u=u-u.min();v=v-v.min()
        i=u.astype(int);j=v.astype(int)
        a,b=u-i,v-j
        field=rng.uniform(-1,1,(j.max()+2,i.max()+2)).astype('f')
        return (field[j,i]*(1-np.maximum(a,b))+field[j+1,i+1]*np.minimum(a,b)
                +field[j,i+1]*np.maximum(0,a-b)+field[j+1,i]*np.maximum(0,b-a))
    u=cc+.54*rr+1.6*fabric
    v=rr-.35*cc+.93*fabric
    rock=plane(u/15,v/6,432)
    joints=plane((cc-.44*rr)/7,(rr+.47*cc)/13,630)
    breaks=plane(u/4,v/2.5,351)
    surface=np.maximum(.76*abs(rock),.64*abs(joints))
    stepedge=np.clip((rock+.16*breaks)*5,-1,1)
    strength=np.maximum(edge,.38*smooth(-main/np.maximum(cell,.001)))
    chips=-cell*strength*taper*(2.45*surface+.63*stepedge+.84*abs(breaks)+.25)
    return (broad,fine,main,twigs,chips,full(extra)),paths,full(trough)

def roll_field(x,y,unit):
    # Irregular meadow swells in the same coordinates on both meshes.
    a=x/unit; b=y/unit
    u=a+84*np.sin(b/340+a/480)+41*np.cos(a/210-b/265)
    v=b+66*np.sin(a/290+b/420)
    low=.41*np.sin(u/248+v/317)+.29*np.cos(v/151-u/365)
    low+=.18*np.cos(u/105+v/138)+.12*np.sin(v/81-u/151)
    return unit*57*(.5+.5*low)**1.65

def floor_mesh(obj,unit,level):
    for c in obj.children:
        if c.get("alpine_valley_floor"):return
    nx,ny=601,451
    x,y=np.meshgrid(np.linspace(-6000,6000,nx),np.linspace(-4500,4500,ny))
    x[:,0]=-60000;x[:,-1]=60000;y[0]=-60000;y[-1]=60000
    x*=unit;y*=unit
    verts=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,level))).astype('f')
    idx=np.arange(x.size).reshape(y.shape)[:-1,:-1].ravel()
    mesh=bpy.data.meshes.new('Rolling valley')
    mesh.from_pydata(verts.tolist(),[],(idx[:,None]+[0,1,nx+1,nx]).tolist())
    mesh.update()
    child=bpy.data.objects.new('Valley floor',mesh)
    obj.users_collection[0].objects.link(child)
    child.parent=obj
    child['alpine_valley_floor']=True
    if obj.data.materials and obj.data.materials[0]:mesh.materials.append(obj.data.materials[0])
    child.shape_key_add(name='Basis')
    key=child.shape_key_add(name='Alpine | Valley rolls',from_mix=False)
    fade=smooth((5500-abs(x/unit))/1300)*smooth((4100-abs(y/unit))/900)
    verts[:,2]+=(roll_field(x,y,unit)*fade).ravel()
    key.data.foreach_set('co',verts.ravel())
    driver=key.driver_add('value').driver
    driver.type='AVERAGE'
    var=driver.variables.new()
    var.type='SINGLE_PROP'
    var.targets[0].id_type='KEY'
    var.targets[0].id=obj.data.shape_keys
    var.targets[0].data_path='key_blocks["Alpine | Valley rolls"].value'

def apply(obj,steps,group,broad,fine,trunks,tributaries,bend,asym,limit,chips,gravity,width,beds,fractures,outlets,spurs,foot,floor_level,joining,rolls,make_floor,splay,skyline,crest_group):
    mesh=obj.data
    basis=mesh.shape_keys.reference_key.data if mesh.shape_keys else mesh.vertices
    xyz=np.empty((len(basis),3),'f')
    basis.foreach_get('co',xyz.ravel())
    if not np.isfinite(xyz).all():raise ValueError('Invalid vertex coordinates')
    axis,ix,counts=np.unique(xyz[:,0],return_inverse=True,return_counts=True)
    if min(len(axis),counts[0])<17 or not np.all(counts==counts[0]):
        raise ValueError('Expected a heightfield with equal vertex counts in each local X column')
    order=np.lexsort((xyz[:,1],xyz[:,0]))
    iy=np.empty(len(ix),dtype=int)
    iy[order]=np.arange(len(ix))%counts[0]
    x,y,z=xyz[order].reshape(len(axis),-1,3).transpose(2,1,0)
    if np.any(np.diff(y,axis=0)<=0):raise ValueError('Duplicate XY position')
    if len(mesh.polygons)!=(len(axis)-1)*(counts[0]-1):
        raise ValueError('Expected an unbroken grid of quads')
    edges=np.empty((len(mesh.edges),2),'i')
    mesh.edges.foreach_get('vertices',edges.ravel())
    a,b=edges.T
    if np.any(abs(iy[a]-iy[b])+abs(ix[a]-ix[b])!=1):
        raise ValueError('Edges must follow grid rows and columns')
    mask=np.ones_like(z)
    if group:
        g=obj.vertex_groups.get(group)
        if g is None:raise ValueError('Missing vertex group '+group)
        mask[iy,ix]=[next((a.weight for a in v.groups if a.group==g.index),0.) for v in mesh.vertices]
    names=('Alpine | Broad valleys','Alpine | Fine gullies','Alpine | Main channels','Alpine | Tributaries','Alpine | Bank facets','Alpine | Downstream width','Alpine | Resistant beds','Alpine | Fracture planes','Alpine | Valley outlets','Alpine | Triangular spurs','Alpine | Valley transition','Alpine | Joining ridges','Alpine | Valley rolls','Alpine | Summit directions','Alpine | Angular crest')
    if mesh.shape_keys:
        if not mesh.shape_keys.use_relative:raise ValueError('Requires relative shape keys')
        if any(name in mesh.shape_keys.key_blocks for name in names) and not mesh.get('alpine_erosion'):
            raise ValueError('Shape key names already in use')
    changes,paths,trough=solve(z,x,y,steps,mask,bend,asym,gravity)
    amounts=(broad,fine,trunks,tributaries,chips,width)
    scale=max(.001,float(np.median(np.diff(x[0]))))
    if limit:
        # A soft knee limits the combined incision at the selected mix.
        # Apply the same ratio to overlapping layers so no positive
        # compensation key can leave a mound when a channel is muted.
        total=np.maximum(0,-sum(a*d for a,d in zip(amounts,changes)))
        cap=8.4*np.sqrt(abs(np.gradient(x,axis=1)*np.gradient(y,axis=0)))
        # Do not let sparse sampling near the toe inflate the depth budget.
        cap=np.minimum(cap,scale*8.6)
        ratio=total/np.maximum(cap,.001)
        gain=(1-limit)+limit/(1+ratio**4)**.25
        changes=tuple(d*gain for d in changes)
    # Sloping contacts in physical XYZ. Cut the overlying softer stone
    # down to the contact, leaving the resistant bed itself intact.
    cut=np.maximum(0,-sum(a*d for a,d in zip(amounts,changes)))
    height=(z-cut-.155*x+.067*y)/scale
    height+=6.2*np.sin(x/(scale*102)+y/(scale*148))+.48*bedrock(z.shape,117)
    ledge=np.zeros_like(z)
    for period,offset,seed in [(43,3,642),(57,26,893),(79,45,91)]:
        block=bedrock(z.shape,seed)
        phase=np.mod(height+offset+1.8*block,period)
        shelf=np.maximum(0,np.minimum(phase,8.6-.92*phase))
        exposure=smooth(.48+1.85*average(block,10))
        ledge=np.maximum(ledge,shelf*exposure)
    weight=smooth(cut/(scale*2.7))*mask
    relief=scale*weight*ledge
    if limit:
        relief*=1-limit*smooth((cut/scale-5.8)/4)
    # Fit small planar scars within the outcrops. Each scar intersects
    # a slanted floor and joint faces in physical XY coordinates.
    surface=z-cut-beds*relief
    low=1-smooth(((z-z.min())/max(.001,float(np.ptp(z)))-.22)/.54)
    exposed=smooth((.5*ledge+average(ledge,5))*.66)*smooth(relief/(.15*scale))*(relief>.001*scale)
    broken=np.zeros_like(z)
    base=average(surface,9)
    dy=np.gradient(base,axis=0)/np.gradient(y,axis=0)
    dx=(np.gradient(base,axis=1)-dy*np.gradient(y,axis=1))/np.gradient(x,axis=1)
    rng=np.random.default_rng(8143)
    nr,nc=z.shape
    for stride,angle in [(21,.32),(13,-.69)]:
        for i in range(0,nr,stride):
            for j in range(0,nc,stride):
                r=i+rng.integers(stride)
                c=j+rng.integers(stride)
                if r>=nr or c>=nc:continue
                q=np.s_[max(0,r-stride):r+stride,max(0,c-stride):c+stride]
                if not exposed[q].any():continue
                a=angle+rng.uniform(-.17,.17)
                u=(x[q]-x[r,c])/scale
                v=(y[q]-y[r,c])/scale
                along=u*np.cos(a)+v*np.sin(a)
                across=v*np.cos(a)-u*np.sin(a)
                span=stride*rng.uniform(.39,.75)
                side=np.minimum(span-abs(along),.77*span-abs(across+.18*along))
                side=np.minimum(side,.78*span-.51*along+.79*across)
                floor=base[r,c]+scale*(.57*(dx[r,c]*u+dy[r,c]*v)+
                    rng.uniform(-.36,.36)*along+rng.uniform(-.68,.68)*across-rng.uniform(.9,2.9))
                scar=np.minimum(surface[q]-floor,scale*side*1.17)
                np.maximum(broken[q],scar,out=broken[q])
    damage=broken*exposed*smooth(cut/(scale*1.7))*(.32+.79*low)*np.minimum(1,mask*1.45)
    budget=np.maximum(0,scale*10.1-cut-beds*relief)
    damage=np.minimum(damage,scale*(1.85+1.95*low))
    damage+=limit*(np.minimum(damage,budget)-damage)
    changes=changes+(-relief,-damage)
    amounts=amounts+(beds,fractures)
    # Smooth the channel floor toward a low-frequency cross section.
    # Leave existing incisions and the eight source keys intact.
    unit=max(.001,float(np.ptp(x))/5000)
    depth=cut+beds*relief+fractures*damage
    target=.58*depth+.42*average(depth,30)+unit*38*trough
    outlet=np.maximum(0,target-depth)*smooth(trough/.25)
    changes=changes+(-outlet,)
    amounts=amounts+(outlets,)
    # Trace interfluves between the major drainage paths on both flanks.
    delta=np.zeros_like(z)
    if np.ptp(z)>0:
        nr,nc=z.shape
        axis=x[0]
        cols=np.arange(nc)
        top=np.argmax(z,axis=0)
        def blur(line,radius):
            n=max(1,min(nc//3,int(radius*unit/scale)))
            w=np.hanning(2*n+3)[1:-1]
            return np.convolve(np.pad(line,n,mode='edge'),w/w.sum(),'valid')
        crest=blur(y[top,cols],175)
        relief=blur(z[top,cols]-z.min(),330)
        for side in (-1,1):
            dist=side*(y-crest)/unit
            # Find local highs away from established outlets at several
            # distances down the face, then trace each divide upslope.
            stations=[260,520,830,1120,1430,1770]
            scores=[]
            for d in stations:
                r=np.argmin(abs(dist-d),axis=0)
                heights=blur(z[r,cols]/unit,160)
                scores.append(heights-blur(heights,560)-115*blur(trough[r,cols],180))
            score=.45*scores[2]+.35*scores[3]+.2*scores[4]
            seeds=[]
            for j in np.argsort(-score):
                if score[j]<-15:break
                if min(axis[j]-axis[0],axis[-1]-axis[j])<230*unit:continue
                if all(abs(axis[j]-axis[k])>720*unit for k in seeds):seeds.append(j)
            rng=np.random.default_rng(692+side)
            for j in sorted(seeds):
                tracks=[]
                for k,quality in enumerate(scores):
                    offset=(axis-axis[j])/unit
                    best=np.argmax(quality-.0012*offset**2)
                    tracks.append(float(axis[best]))
                track=np.convolve(np.pad(tracks,1,mode='edge'),[.22,.56,.22],'valid')
                centre=np.interp(dist,stations,track)
                start=rng.uniform(215,410)
                t=np.clip((dist-start)/(1530-start),0,1)
                width=(74+584*t)*rng.uniform(.83,1.22)
                lateral=(x-centre)/unit
                u=abs(lateral)/(width*np.where(lateral<0,1.14,.91))
                tent=np.clip(1-u,0,1)
                envelope=smooth(t/.51)*smooth((1940-dist)/845)
                gain=min(1.,relief[j]/(1200*unit))
                ridge=unit*gain*rng.uniform(155,213)*envelope*tent
                np.maximum(delta,ridge,out=delta)
        rr,cc=np.indices(z.shape)
        margin=smooth(np.minimum.reduce((rr,cc,nr-1-rr,nc-1-cc))/10)
        valleys=unit*23*average(trough,100)
        delta=(average(delta,8)*(1-.98*smooth(average(trough,145)/.49))-valleys)*margin*np.minimum(1,mask*1.5)
    changes=changes+(delta,)
    amounts=amounts+(spurs,)
    # Fit a broad toe to the combined surface. The toe reaches the
    # floor tangentially and preserves large-scale outlet depressions.
    toe=np.zeros_like(z)
    if np.ptp(z)>0:
        h=(z+sum(a*d for a,d in zip(amounts,changes))-floor_level)/unit
        # Smooth short-wavelength cuts only at the foot.
        broad_h=average(h,100)
        raw=h+(broad_h-h)*(.98-.48*smooth((broad_h-5)/100))*(1-smooth((broad_h-90)/135))
        start=23-12*smooth(trough/.42)
        end=188-32*smooth(trough/.42)
        t=np.clip((raw+start)/(end+start),0,1)
        # Cubic Hermite contact with a horizontal toe and unit upper slope.
        ramp=t*t*((3-2*t)*end+(t-1)*(end+start))
        fitted=np.where(raw>end,raw,np.where(raw < -start,-(raw+start)**2/(30+abs(raw+start)),ramp))
        influence=smooth(margin*mask/.32)*smooth((h+130)/45)
        toe=unit*(fitted-h)*influence
    changes=changes+(toe,)
    amounts=amounts+(foot,)
    branches=np.zeros_like(z)
    meadow=np.zeros_like(z)
    if np.ptp(z)>0:
        surface=h+foot*toe/unit
        distance=abs(y-crest)/unit
        # Find secondary divides at the upper face. Each pair bends inward
        # toward its parent, exchanging narrow ribs for a common shoulder.
        for side in (-1,1):
            d=side*(y-crest)/unit
            rng=np.random.default_rng(349+side)
            row=np.argmin(abs(d-365),axis=0)
            profile=blur(surface[row,cols],94)
            prominence=profile-blur(profile,415)
            roots=[]
            for j in np.argsort(-prominence):
                if prominence[j]<-10:break
                if all(abs(axis[j]-axis[k])>385*unit for k in roots):roots.append(j)
            ribs=np.zeros_like(z)
            grooves=np.zeros_like(z)
            for j in sorted(roots):
                join=rng.uniform(540,995)
                t=smooth((d-65)/(join-65))
                centre=(axis[j]/unit+rng.uniform(-140,140)*t+28*np.sin(d/158+rng.uniform(0,6)))
                across=x/unit-centre
                split=(1-t)*rng.uniform(103,182)
                width=35+143*t
                rib=np.clip(1-abs(abs(across)-split*np.where(across>0,1.08,.82))/width,0,1)
                notch=smooth(1-abs(across)/(38+split*.44))*(1-smooth((t-.36)/.56))
                envelope=smooth((d-(62+68*np.sin(j*3.1+side)))/235)*smooth((join+290-d)/455)
                np.maximum(ribs,rib*envelope*rng.uniform(32,59),out=ribs)
                np.maximum(grooves,notch*envelope*rng.uniform(19,35),out=grooves)
            branches+=ribs-grooves
        # Diminish the repeated broad summit profile on upper slopes.
        coarse=average(surface[::5,::5],40)
        wide=average(coarse,160)
        def expand(grid):
            v=np.array([np.interp(cols,cols[::5],r) for r in grid])
            return np.array([np.interp(np.arange(nr),np.arange(nr)[::5],r) for r in v.T]).T
        upper=smooth((distance-65)/215)*smooth((980-distance)/465)
        branches=average(branches,10)-.42*upper*(expand(coarse-wide)+spurs*delta/unit)
        branches*=unit*smooth((surface-150)/270)*margin*mask*(1-smooth(trough/.25))
        meadow=roll_field(x,y,unit)*(1-smooth((surface-18)/175))*smooth(mask/.32)
    changes=changes+(branches,meadow)
    amounts=amounts+(joining,rolls)
    # Shift the upper divides at fixed physical Y. Sampling in row
    # coordinates would drag the undulating crest up and down the face.
    shift=np.zeros_like(z)
    if np.ptp(z)>0:
        summit=axis[np.argmax(blur(z[top,cols],190))]
        u=(x-summit)/unit
        v=(y-crest)/unit
        peak=.42+.58*np.exp(-(u/1090)**2)
        current=surface+joining*branches/unit+rolls*meadow/unit
        band=smooth((current-395)/365)*smooth((distance-24)/165)*smooth((985-distance)/440)
        # Interleaved groups fan out from offset notches in the crest.
        dx=peak*(108*np.sin(u/211+v/205+.52)+48*np.sin(u/125-v/163+1.4)
            +36*np.cos(u/455+v/112))
        levels=np.linspace(y.min(),y.max(),2*nr)
        middle=average(current,3)
        grid=np.array([np.interp(levels,b,a) for b,a in zip(y.T,middle.T)]).T
        def sample(pos):
            j=np.clip(np.searchsorted(axis,pos)-1,0,nc-2)
            a=np.clip((pos-axis[j])/(axis[j+1]-axis[j]),0,1)
            t=(y-levels[0])/(levels[-1]-levels[0])*(len(levels)-1)
            i=np.clip(t.astype(int),0,len(levels)-2)
            b=t-i
            return ((1-a)*((1-b)*grid[i,j]+b*grid[i+1,j])+
                    a*((1-b)*grid[i,j+1]+b*grid[i+1,j+1]))
        moved=sample(x+unit*dx)-sample(x)
        # A short oblique spur below the high point breaks up the
        # broad face where the two main fans separate.
        d=distance
        axis_offset=38-.64*(d-195)+36*np.sin(d/128)
        cross=u-axis_offset
        span=60+.19*d
        rib=np.maximum(0,1-abs(cross)/span)
        notch=np.maximum(0,1-abs(cross+.88*span)/(.61*span))
        shoulder=(44*rib-24*notch)*smooth((d-108)/195)*smooth((760-d)/315)
        shift=unit*band*mask*margin*(91*np.tanh(moved/91)+average(shoulder,5))
    changes=changes+(shift,)
    amounts=amounts+(splay,)
    crest_mask=mask
    if crest_group:
        g=obj.vertex_groups.get(crest_group)
        if g is None:raise ValueError('Missing vertex group '+crest_group)
        crest_mask=np.zeros_like(z)
        crest_mask[iy,ix]=[next((a.weight for a in v.groups if a.group==g.index),0.) for v in mesh.vertices]
    cap=np.zeros_like(z)
    if np.ptp(z)>0:
        # Use the actual high line of the mixed terrain. Keep the highest
        # point as a landmark between two uneven sets of bedding steps.
        face=current+splay*shift/unit
        high=np.argmax(face,axis=0)
        line=face[high,cols]
        xx=(axis-axis[line.argmax()])/unit
        extent=np.minimum(1.,np.ptp(line)/500)
        rng=np.random.default_rng(4165)
        anchors=[(0.,line.max()+14)]
        for direction in [-1,1]:
            pos=0.
            while pos<max(abs(xx)):
                run=rng.uniform(123,264)
                step=rng.uniform(21,49)
                for off,amount in [(run*rng.uniform(.09,.26),-.36),(run*rng.uniform(.43,.64),.64),(run*rng.uniform(.69,.86),rng.uniform(-.17,.54)),(run,-.59)]:
                    k=direction*(pos+off)
                    h=float(np.interp(k,xx,line))
                    anchors.append((k,min(line.max()+6,h+step*amount)))
                pos+=run
        xp,hp=zip(*sorted(anchors))
        target=np.interp(xx,xp,hp)
        # Oblique joints run a short distance down both faces.
        dy=(y-y[high,cols])/unit
        drift=.30*dy+abs(dy)*(.32*np.sin(xx/148)+.19*np.cos(xx/71))
        def block(scale,amplitude):
            xp=np.arange(xx.min()-400,xx.max()+400,scale)
            return np.interp(xx+drift,xp,rng.uniform(-amplitude,amplitude,len(xp)))
        diff=np.interp(xx+drift,xx,target-line)+block(49,12)+block(19,5.2)+block(10,2.4)
        weight=smooth((face-line.min())/max(1.,np.ptp(line)*.62))
        weight*=smooth((face/max(.001,float(line.max()))-.30)/.18)
        weight*=.40+.60*np.exp(-(xx/1090)**2)
        cap=unit*extent*margin*crest_mask*weight*diff*smooth((228-abs(dy))/196)
    changes=changes+(cap,)
    amounts=amounts+(skyline,)
    if not all(np.isfinite(v).all() for v in changes):raise ValueError('Non-finite erosion result')
    if not mesh.shape_keys:obj.shape_key_add(name='Basis',from_mix=False)
    for name,d,value in zip(names,changes,amounts):
        key=mesh.shape_keys.key_blocks.get(name) or obj.shape_key_add(name=name,from_mix=False)
        co=xyz.copy()
        co[:,2]+=d[iy,ix]
        key.data.foreach_set('co',co.ravel())
        key.relative_key=mesh.shape_keys.reference_key
        key.value=value
    if 'AlpineDrainage' not in mesh.attributes or mesh.get('alpine_flow_owned'):
        attr=mesh.attributes.get('AlpineDrainage')
        if attr is None:attr=mesh.attributes.new('AlpineDrainage','FLOAT','POINT')
        attr.data.foreach_set('value',paths[iy,ix].astype('f'))
        mesh['alpine_flow_owned']=True
    if make_floor:floor_mesh(obj,unit,floor_level)
    mesh['alpine_erosion']=True
    mesh.update()

class Erode(bpy.types.Operator):
    bl_idname='mesh.alpine_erode'
    bl_label='Alpine Erosion'
    bl_options={'REGISTER','UNDO'}
    steps:IntProperty(name='Incision passes',min=1,max=24,default=7)
    mask:StringProperty(name='Vertex group',description='Optional erosion weights, zero protects terrain')
    broad:FloatProperty(name='Broad valleys',min=0,max=1,default=.42)
    fine:FloatProperty(name='Fine gullies',min=0,max=1,default=.55)
    trunks:FloatProperty(name='Main channels',min=0,max=1,default=.85)
    tributaries:FloatProperty(name='Tributaries',min=0,max=1,default=.85)
    gravity:FloatProperty(name='Follow steep slopes',min=0,max=1,default=.95,description='Reduce sideways steering between 31 and 61 degrees, using the physical grid spacing')
    bend:FloatProperty(name='Channel deflection',min=0,max=1,default=.94)
    asym:FloatProperty(name='Unequal banks',min=0,max=1,default=.95)
    limit:FloatProperty(name='Deep cut restraint',min=0,max=1,default=.86,description='Compress overlapping cuts at the current mix. Run again to recalculate after changing the mix')
    chips:FloatProperty(name='Bank facets',min=0,max=1,default=.92)
    width:FloatProperty(name='Downstream width',min=0,max=1,default=.85,description='Spread channels as upstream catchment area increases')
    beds:FloatProperty(name='Resistant beds',min=0,max=1,default=.86,description='Cut softer rock down to inclined contacts at this mix. Rebuild after major changes in erosion')
    fractures:FloatProperty(name='Fracture planes',min=0,max=1,default=.85,description='Break exposed beds along intersecting joints, favouring the lower slopes')
    outlets:FloatProperty(name='Valley outlets',min=0,max=1,default=.9,description='Broaden the largest drainage paths into low-elevation troughs at the current layer mix')
    spurs:FloatProperty(name='Triangular spurs',min=0,max=1,default=.55,description='Build broad interlocking divides and valleys on both sides of an X-aligned ridge')
    foot:FloatProperty(name='Valley transition',min=0,max=1,default=1,description='Ease the lower slopes into the floor at this layer mix. Rebuild after major changes')
    floor_level:FloatProperty(name='Valley floor Z',default=0,description='Elevation of the valley floor in terrain local coordinates')
    joining:FloatProperty(name='Joining ridges',min=0,max=1,default=.85,description='Separate upper divides into narrow branches that merge downhill')
    rolls:FloatProperty(name='Valley rolls',min=0,max=1,default=.82,description='Undulate the low ground and the linked floor together')
    make_floor:BoolProperty(name='Create matching valley floor',default=False,description='Add a linked floor if this terrain has none')
    splay:FloatProperty(name='Summit directions',min=0,max=1,default=.9,description='Angle upper ridges around the highest peak. Rebuild at the desired lower layer mix')
    skyline:FloatProperty(name='Angular crest',min=0,max=1,default=.55,description='Shape broad stepped shoulders and asymmetric notches along the summit')
    crest_group:StringProperty(name='Crest group',description='Optional separate skyline mask. Leave empty to respect the erosion group')
    @classmethod
    def poll(cls,c):
        o=c.active_object
        return o and o.type=='MESH' and o.mode=='OBJECT' and not o.data.library and o.data.users==1
    def invoke(self,c,event):return c.window_manager.invoke_props_dialog(self)
    def execute(self,c):
        try:apply(c.active_object,self.steps,self.mask,self.broad,self.fine,self.trunks,self.tributaries,self.bend,self.asym,self.limit,self.chips,self.gravity,self.width,self.beds,self.fractures,self.outlets,self.spurs,self.foot,self.floor_level,self.joining,self.rolls,self.make_floor,self.splay,self.skyline,self.crest_group)
        except ValueError as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}

def menu(self,context):self.layout.operator(Erode.bl_idname)
def register():
    bpy.utils.register_class(Erode)
    bpy.types.VIEW3D_MT_object.append(menu)
def unregister():
    bpy.types.VIEW3D_MT_object.remove(menu)
    bpy.utils.unregister_class(Erode)
