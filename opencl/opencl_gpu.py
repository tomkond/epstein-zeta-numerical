"""Minimal OpenCL 1.2 bindings for the two numerical passes. No SDK needed."""
import ctypes as C
from ctypes.util import find_library
from pathlib import Path
import sys
import struct
from array import array

P, U, I, Z, L = C.c_void_p, C.c_uint32, C.c_int32, C.c_size_t, C.c_uint64
ref = C.byref

def check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with OpenCL status {status}")

def loader():
    try:
        if sys.platform == 'win32':
            lib = C.WinDLL("OpenCL.dll", winmode=0x800)
        else:
            lib = C.CDLL(find_library("OpenCL") or "libOpenCL.so.1")
    except OSError as e:
        raise RuntimeError("The OpenCL loader is missing. Install the GPU vendor's OpenCL driver.") from e
    def function(name, result, *args):
        f = getattr(lib,"cl"+name)
        f.argtypes = args
        f.restype = result
    function('GetPlatformIDs', I,U,P,P)
    function('GetDeviceIDs', I,P,L,U,P,P)
    function('GetDeviceInfo', I,P,U,Z,P,P)
    function('CreateContext', P,P,U,P,P,P,P)
    function('CreateCommandQueue', P,P,P,L,P)
    function('CreateProgramWithSource', P,P,U,P,P,P)
    function('BuildProgram', I,P,U,P,C.c_char_p,P,P)
    function('GetProgramBuildInfo', I,P,P,U,Z,P,P)
    function('CreateKernel', P,P,C.c_char_p,P)
    function('CreateBuffer', P,P,L,Z,P,P)
    function('SetKernelArg', I,P,U,Z,P)
    function('EnqueueNDRangeKernel', I,P,P,U,P,P,P,U,P,P)
    function('EnqueueFillBuffer', I,P,P,P,Z,Z,Z,U,P,P)
    function('EnqueueReadBuffer', I,P,P,U,Z,Z,P,U,P,P)
    function('EnqueueWriteBuffer', I,P,P,U,Z,Z,P,U,P,P)
    function('Finish', I,P)
    for name in ['MemObject','Kernel','Program','CommandQueue','Context']:
        function('Release'+name,I,P)
    return lib

def devices(lib):
    count=U()
    check(lib.clGetPlatformIDs(0,None,ref(count)), 'Platform discovery')
    platforms=(P*count.value)()
    check(lib.clGetPlatformIDs(count,platforms,None), 'Platform list')
    found=[]
    for plat in platforms:
        err=lib.clGetDeviceIDs(plat,4,0,None,ref(count))  # CL_DEVICE_TYPE_GPU
        if err==-1: continue
        check(err, 'GPU discovery')
        devs=(P*count.value)()
        check(lib.clGetDeviceIDs(plat,4,count,devs,None), 'GPU list')
        for dev in devs:
            def info(code, numeric=False, optional=False):
                buf=C.create_string_buffer(16384)
                size=Z()
                ret=lib.clGetDeviceInfo(dev,code,len(buf),buf,ref(size))
                if ret and optional: return 0 if numeric else ''
                check(ret, 'GPU information')
                if numeric: return int.from_bytes(buf.raw[:size.value], 'little')
                return buf.value.decode(errors='replace').strip()
            name=info(0x102b)
            vendor=info(0x102c)
            board=info(0x4038,optional=True) if info(0x1001,True)==0x1002 else ''
            details=dict(id=len(found),name=board or name,chip=name,vendor=vendor,
                         driver=info(0x102d),units=info(0x1002,True),
                         fp64=bool(info(0x1032,True,True)) and 'cl_khr_fp64' in info(0x1030).split(),
                         unified=bool(info(0x1035,True,True)),memory=info(0x101f,True),
                         max_group=info(0x1004,True),little=bool(info(0x1026,True)))
            found.append((dev,details))
    return found

def show():
    entries=devices(loader())
    if not entries: raise RuntimeError("The OpenCL driver reported no GPU.")
    for _,d in entries:
        print(f"[{d['id']}] {d['name']} ({d['chip']})  {d['memory']/2**30:.1f} GiB"
              f"  FP64={d['fp64']}  driver={d['driver']}")

def select(entries, which):
    eligible=[e for e in entries if e[1]['fp64'] and e[1]['max_group']>=128 and e[1]['little']]
    if which.isdecimal() and len(which)<=2:
        eligible=[e for e in eligible if e[1]['id']==int(which)]
    elif which.lower()!='auto':
        term={'amd':'amd','radeon':'radeon','nvidia':'nvidia'}.get(which.lower(),which.lower())
        eligible=[e for e in eligible if term in ' '.join((e[1]['name'],e[1]['vendor'],e[1]['chip'])).lower()
                  or (term=='amd' and 'Advanced Micro Devices' in e[1]['vendor'])]
    if not eligible:
        raise RuntimeError(f"No suitable GPU for {which!r}. Run 'python run.py devices'. FP64 and 128 lanes required.")
    return max(eligible,key=lambda e:(not e[1]['unified'], e[1]['units'],e[1]['memory']))

def arrptr(a):
    assert isinstance(a,array) and len(a)>0
    return P(a.buffer_info()[0])

class GPU:
    def __init__(self,which='auto'):
        if sys.byteorder!='little' or struct.calcsize('P')!=8:
            raise RuntimeError("Use 64-bit little-endian Python.")
        lib=self.lib=loader()
        device,self.info=select(devices(lib),str(which))
        self.device=P(device)
        self.handles=[]
        status=I()
        self.ctx=self.owned('Context',lib.clCreateContext(None,1,ref(self.device),None,None,ref(status)),status)
        self.q=self.owned('CommandQueue',lib.clCreateCommandQueue(self.ctx,self.device,0,ref(status)),status)
        self.kernels={}
        code=(Path(__file__).with_name('epstein.cl')).read_bytes()
        src=C.c_char_p(code)
        self.prog=self.owned('Program',lib.clCreateProgramWithSource(self.ctx,1,ref(src),None,ref(status)),status)
        err=lib.clBuildProgram(self.prog,1,ref(self.device),b'-cl-std=CL1.2',None,None)
        if err:
            buf=C.create_string_buffer(131072)
            lib.clGetProgramBuildInfo(self.prog,self.device,0x1183,len(buf),buf,None)
            raise RuntimeError(f"OpenCL compiler status {err}\n"+buf.value.decode(errors='replace'))

    def owned(self,what,handle,status):
        check(status.value,'Create '+what)
        h=P(handle)
        self.handles.append((what,h))
        return h

    def alloc(self,n):
        status=I()
        return self.owned('MemObject',self.lib.clCreateBuffer(self.ctx,1,n,None,ref(status)),status)

    def upload(self,values):
        h=self.alloc(len(values)*values.itemsize)
        self.write(h,values)
        return h

    def write(self,h,values):
        check(self.lib.clEnqueueWriteBuffer(self.q,h,1,0,len(values)*values.itemsize,arrptr(values),0,None,None),'GPU write')

    def read(self,h,n,fmt='d'):
        out=array(fmt,[0])*n
        check(self.lib.clEnqueueReadBuffer(self.q,h,1,0,n*out.itemsize,arrptr(out),0,None,None),'GPU read')
        return out

    def clear(self,h,size):
        check(self.lib.clEnqueueFillBuffer(self.q,h,ref(U(0)),4,0,size,0,None,None),'GPU clear')

    def launch(self,name,groups,*args):
        if not groups: return
        if name not in self.kernels:
            status=I()
            self.kernels[name]=self.owned('Kernel',self.lib.clCreateKernel(
                self.prog,name.encode(),ref(status)),status)
        k=self.kernels[name]
        for j,arg in enumerate(args):
            check(self.lib.clSetKernelArg(k,j,C.sizeof(arg),ref(arg)),f'{name}, argument {j}')
        check(self.lib.clEnqueueNDRangeKernel(self.q,k,1,None,ref(Z(groups*128)),ref(Z(128)),0,None,None),name)

    def __enter__(self): return self
    def __exit__(self,*args):
        self.lib.clFinish(self.q)
        for what,h in reversed(self.handles):
            getattr(self.lib,'clRelease'+what)(h)
        self.handles.clear()

if __name__=='__main__': show()

