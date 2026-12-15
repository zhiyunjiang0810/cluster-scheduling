def endpoint(a,b):
    v=(3*a-b)/2
    if v*a<=0: return 0.
    if a*b<0 and abs(v)>abs(3*a):return 3*a
    return v
def pchip(z):
    """Piecewise cubic Hermite interpolation for unit steps in subset size k.
    Use harmonic means of adjacent slopes. At reversals set the slope to zero.
    Control points encode a visual guide, never additional measurements."""
    d=[b-a for a,b in zip(z,z[1:])]
    m=[endpoint(d[0],d[1])]+[2*a*b/(a+b) if a*b>0 else 0. for a,b in zip(d,d[1:])]+[endpoint(d[-1],d[-2])]
    pts=[f'(0,{z[0]:.9f})']
    for j,(a,b) in enumerate(zip(z,z[1:])):
        left=a+m[j]/3
        right=b-m[j+1]/3
        # The cubic stays inside its endpoints' range by the convex hull property.
        for v in [left,right]:
            assert min(a,b)-1.e-9<=v<=max(a,b)+1.e-9
        pts.append(f'.. controls ({j+1/3:.9f},{left:.9f}) and ({j+2/3:.9f},{right:.9f}) .. ({j+1},{b:.9f})')
    return ' '.join(pts)

