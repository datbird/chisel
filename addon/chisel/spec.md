Meters, Z-up. One statement/line (name=expr or expr), # comments.
| pipes left to right (tighter than + union, - diff, & intersect). Consumed vars clone.

Primitives (centered):
box(x,y,z) cyl(r,h,segs=48,axis='z') cone(r1,r2,h,axis='z') sphere(r) torus(R,r,axis='z') plane(x,y) profile(pts)|extrude(h) revolve(pts,segs=64) tube(pts,r,smooth=0)

Ops:
bevel(sel,d,segs=1) shell(d,open=top,floor=) extrude(sel,d) inset(sel,d,depth=0) subdivide(n) smooth(n) mirror(axis) array(n,offset) decimate(ratio)

Selectors & attrs:
Axes x y z (+z). vertical horizontal top bottom sides top_rim bottom_rim outer_rim corners faces(normal=+z,z=) edges(longest=N,axis=,z=)
.center .bbox .dims .top.corners .bottom.corners

Place & scene:
at(x,y,z) at(x0=,y0=,z0=,x1=,y1=,z1=) on(o) align(o,x=center) gap(o,d,axis='+x') place(pts,inset=0) rot(x,y,z) scale(x,y,z) mat(name,color,rough,metal) parent(o) hide() delete(confirm=True)

Examples:
p = box(2,1,.2) | at(z0=0) | bevel(vertical,.05)
revolve([(0,0),(.4,0),(.2,.5),(0,.5)])
tube([(0,0,.2),(.5,0,.4),(0,0,.6)],.05,smooth=2)
