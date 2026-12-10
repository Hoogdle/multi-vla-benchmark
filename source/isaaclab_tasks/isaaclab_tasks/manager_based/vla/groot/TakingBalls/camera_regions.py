"""Fixture-only image masks for the canonical TakingBalls cameras.

Projects the two fixed basket bounding cuboids using the configured camera optics.
No ball position, color, count, task plan, or memory enters this calculation.
"""
from itertools import product
import numpy as np
from PIL import Image, ImageDraw

EYES={'external_north':(-1.85,.75,2.4),'external_south':(-1.15,-.75,2.4)}
TARGET=(-1.5,0.,.65)
BASKETS={'north':(-1.08853,.76458,.620),'south':(-1.93706,-.78760,.620)}


def hull(points):
    points=sorted(set(tuple(p) for p in points))
    def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lower=[]
    for p in points:
        while len(lower)>=2 and cross(lower[-2],lower[-1],p)<=0:lower.pop()
        lower.append(p)
    upper=[]
    for p in reversed(points):
        while len(upper)>=2 and cross(upper[-2],upper[-1],p)<=0:upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1]+upper[:-1])


def region(view,agent,width,height):
    eye=np.asarray(EYES[view]); target=np.asarray(TARGET)
    z=eye-target;z=z/np.linalg.norm(z)
    x=np.cross([0.,0.,1.],z);x=x/np.linalg.norm(x)
    y=np.cross(z,x)
    center=np.asarray(BASKETS[agent])
    corners=np.asarray([center+[dx,dy,dz] for dx,dy,dz in product((-.225,.225),(-.225,.225),(0.,.18))])
    delta=corners-eye
    depth=-(delta@z)
    focal=width*14.0/20.955
    pixels=np.column_stack((width/2+focal*(delta@x)/depth,height/2-focal*(delta@y)/depth))
    polygon=hull(pixels)
    radial=polygon-polygon.mean(axis=0)
    # Two pixels retain antialiasing at the fixture silhouette.
    return polygon+2*radial/np.linalg.norm(radial,axis=1,keepdims=True)


def masked_basket(image,view,agent):
    polygon=region(view,agent,*image.size)
    mask=Image.new('L',image.size,0)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in polygon],fill=255)
    masked=Image.new('RGB',image.size,(127,127,127))
    masked.paste(image,(0,0),mask)
    lo=np.floor(polygon.min(axis=0)-2).astype(int);hi=np.ceil(polygon.max(axis=0)+2).astype(int)
    return masked.crop((*lo,*hi)).resize((448,448),Image.Resampling.BICUBIC)
