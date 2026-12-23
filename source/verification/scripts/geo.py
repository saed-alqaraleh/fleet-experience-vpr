import ctypes as c,numpy as np
lib=c.CDLL('libproj.so.25')
lib.proj_create.argtypes=[c.c_void_p,c.c_char_p];lib.proj_create.restype=c.c_void_p
proj=lib.proj_create(None,b'+proj=utm +zone=17 +ellps=WGS84')
lib.proj_trans_generic.argtypes=[c.c_void_p,c.c_int]+[c.c_void_p,c.c_size_t,c.c_size_t]*4
def utm(p):
 y,x=np.radians(p).T.copy();n=len(x)
 assert lib.proj_trans_generic(proj,1,x.ctypes.data,8,n,y.ctypes.data,8,n,None,0,0,None,0,0)==n
 return np.c_[x,y]
