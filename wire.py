"""Actual low-bit tensor serialization and fixed authenticated message framing."""
from __future__ import annotations
import struct
import hashlib
import numpy as np
import torch
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC=b"SMF1"

def calibrate(x,codes,lo,scale):
    """Non-amplifying least-squares gain, folded into the affine metadata.

    In exact arithmetic, beta=clip(<x,z>/<z,z>,0,1) minimizes ||x-beta*z||
    over beta in [0,1]. Thus neither output norm nor residual norm exceeds
    ||x||. This avoids the exponential residual amplification possible with
    unscaled low-bit min/max quantization. It adds no wire fields.
    """
    raw=codes.float()*scale+lo
    # Mixed-dtype in-place multiplication retains float64 products without
    # materializing three full float64 client-by-parameter matrices.
    work=x.double();work.mul_(raw)
    cross=work.sum(dim=-1,keepdim=True);del work
    work=raw.double();work.square_()
    norm=work.sum(dim=-1,keepdim=True);del work
    beta=torch.where(norm>0,(cross/norm.clamp_min(1e-300)).clamp(0,1),torch.ones_like(norm)).float()
    offset=lo*beta;step=scale*beta
    return offset,step,codes.float()*step+offset

def packed_length(layout,q):
    # Model length and tensor records are fixed even for constant tensors.
    return 8+sum(2+4*len(shape)+8+((b-a)*q+7)//8 if q!=32 else
                 2+4*len(shape)+8+4*(b-a)
                 for shape,a,b in zip(layout.shapes,layout.offsets[:-1],layout.offsets[1:]))

def pack_codes(codes,q):
    if q==8:return codes.astype(np.uint8,copy=False).tobytes()
    count=8//q;pad=(-len(codes))%count
    if pad:codes=np.pad(codes,(0,pad))
    chunks=codes.reshape(-1,count).astype(np.uint16)
    packed=np.sum(chunks << (np.arange(count,dtype=np.uint16)*q),axis=1).astype(np.uint8)
    return packed.tobytes()

def unpack_codes(data,q,n):
    z=np.frombuffer(data,np.uint8)
    if q==8:return z[:n].copy()
    return ((z[:,None]>>(np.arange(8//q,dtype=np.uint8)*q))&((1<<q)-1)).reshape(-1)[:n].copy()

def serialize(vector,layout,q):
    data=[struct.pack("<4sHH",MAGIC,len(layout.shapes),q)]
    reconstructed=[]
    for shape,a,b in zip(layout.shapes,layout.offsets[:-1],layout.offsets[1:]):
        x=vector[a:b]
        lo=-x.abs().max();scale=(-2*lo)/max(1,(2**q-1)) if q!=32 else x.new_tensor(1.)
        if q==32:
            lo=x.new_tensor(0.);raw=x.detach().cpu().numpy().astype("<f4").tobytes()
        else:
            safe=scale.clamp_min(torch.finfo(torch.float32).tiny)
            codes=(torch.floor(x/safe)+2**(q-1)).clamp(0,2**q-1)
            lo,scale,_=calibrate(x,codes,lo,scale)
            raw=pack_codes(codes.to(torch.uint8).cpu().numpy(),q)
        data.extend([struct.pack("<BB",len(shape),0),struct.pack("<"+"I"*len(shape),*shape),
                     struct.pack("<ff",float(lo),float(scale)),raw])
    out=b"".join(data)
    assert len(out)==packed_length(layout,q)
    return out

def deserialize(payload,layout,device="cpu"):
    magic,count,q=struct.unpack_from("<4sHH",payload)
    if magic!=MAGIC or count!=len(layout.shapes):raise ValueError("Invalid tensor message")
    pos=8;pieces=[]
    for expected,a,b in zip(layout.shapes,layout.offsets[:-1],layout.offsets[1:]):
        ndim,_=struct.unpack_from("<BB",payload,pos);pos+=2
        shape=struct.unpack_from("<"+"I"*ndim,payload,pos);pos+=4*ndim
        if shape!=expected:raise ValueError("Tensor shape mismatch")
        lo,scale=struct.unpack_from("<ff",payload,pos);pos+=8
        n=b-a;length=4*n if q==32 else (n*q+7)//8
        raw=payload[pos:pos+length];pos+=length
        if q==32:x=torch.from_numpy(np.frombuffer(raw,"<f4").copy()).to(device)
        else:x=torch.from_numpy(unpack_codes(raw,q,n)).to(device).float()*scale+lo
        pieces.append(x)
    if pos!=len(payload):raise ValueError("Trailing/short payload")
    return torch.cat(pieces)

def distortion_batch(vectors,layout):
    errors=torch.zeros((len(vectors),4),device=vectors.device)
    den=vectors.square().sum(dim=1)+1e-8
    for a,b in zip(layout.offsets[:-1],layout.offsets[1:]):
        x=vectors[:,a:b];lo=-x.abs().amax(1,keepdim=True);span=-2*lo
        for i,q in enumerate([1,2,4,8]):
            scale=(span/(2**q-1)).clamp_min(torch.finfo(torch.float32).tiny)
            codes=(torch.floor(x/scale)+2**(q-1)).clamp(0,2**q-1)
            _,_,recon=calibrate(x,codes,lo,scale)
            errors[:,i]+=(x-recon).square().sum(1)
    ratios=errors/den[:,None]
    if torch.any(ratios>1.00001):raise AssertionError("Calibrated compressor amplified residual norm")
    return ratios.clamp(0,1)

class ProtectedChannel:
    # Nonces are unique per run key/client/round. Retries reuse identical ciphertext.
    def __init__(self,run_id):
        # Independently preprovisioned random per-client keys; never derive a
        # secret key from the public run identifier or persist it in run logs.
        self.keys={i:AESGCM(AESGCM.generate_key(bit_length=256)) for i in range(600)}
        self.seen=set()
    def seal(self,body,client,round_id,version,kind=0):
        if not (0<=kind<4 and 0<=version<2**30):
            raise ValueError("Message counter out of range")
        header=struct.pack("<III",client,round_id,version | (kind<<30))
        nonce=header
        return header+self.keys[client].encrypt(nonce,body,header)
    def open(self,message):
        header=message[:12];client,rnd,version=struct.unpack("<III",header)
        body=self.keys[client].decrypt(header,message[12:],header)
        ident=(client,rnd,version)
        if ident in self.seen:raise ValueError("Replay rejected")
        self.seen.add(ident)
        return body

WIRE_OVERHEAD=28  # 12-byte explicit counter nonce/header plus 16-byte GCM tag.
CONTROL_BYTES=112  # 84-byte telemetry including 12 float32 observed link rates, plus 28-byte protection.

def serialize_many(vectors,layout,precisions):
    """Same bytes as serialize(), with a single device-to-host code transfer."""
    qs=np.asarray(precisions,dtype=np.int64)
    n=len(vectors);parts=[]
    if np.all(qs==32):
        raw=vectors.detach().cpu().numpy()
        for i in range(n):
            chunks=[struct.pack("<4sHH",MAGIC,len(layout.shapes),32)]
            for shape,a,b in zip(layout.shapes,layout.offsets[:-1],layout.offsets[1:]):
                chunks.extend([struct.pack("<BB",len(shape),0),struct.pack("<"+"I"*len(shape),*shape),
                               struct.pack("<ff",0.,1.),raw[i,a:b].astype("<f4",copy=False).tobytes()])
            parts.append(b"".join(chunks))
        return parts
    if not np.all(np.isin(qs,[1,2,4,8])):raise ValueError("Mixed native/low-bit codec batch")
    codes=torch.empty(vectors.shape,device=vectors.device,dtype=torch.uint8)
    lows=torch.empty((n,len(layout.shapes)),device=vectors.device)
    scales=torch.empty_like(lows)
    divisor=torch.tensor(2**qs-1,device=vectors.device,dtype=torch.float32)[:,None]
    masks={int(q):torch.tensor(qs==q,device=vectors.device)[:,None] for q in np.unique(qs)}
    for j,(a,b) in enumerate(zip(layout.offsets[:-1],layout.offsets[1:])):
        x=vectors[:,a:b]
        lo=-x.abs().amax(1,keepdim=True);span=-2*lo
        scale=torch.zeros_like(span)
        # A scalar divisor uses CUDA's reciprocal multiplication. Match the
        # reference codec's float32 rounding rather than tensor division.
        for q,mask in masks.items():scale=torch.where(mask,span/(2**q-1),scale)
        safe=scale.clamp_min(torch.finfo(torch.float32).tiny)
        code=torch.minimum((torch.floor(x/safe)+(divisor+1)/2).clamp_min(0),divisor)
        lo,scale,_=calibrate(x,code,lo,scale)
        codes[:,a:b]=code.to(torch.uint8)
        lows[:,j]=lo[:,0];scales[:,j]=scale[:,0]
    code_cpu=codes.cpu().numpy();lo_cpu=lows.cpu().numpy();scale_cpu=scales.cpu().numpy()
    for i,q in enumerate(qs):
        chunks=[struct.pack("<4sHH",MAGIC,len(layout.shapes),int(q))]
        for j,(shape,a,b) in enumerate(zip(layout.shapes,layout.offsets[:-1],layout.offsets[1:])):
            chunks.extend([struct.pack("<BB",len(shape),0),struct.pack("<"+"I"*len(shape),*shape),
                           struct.pack("<ff",float(lo_cpu[i,j]),float(scale_cpu[i,j])),
                           pack_codes(code_cpu[i,a:b],int(q))])
        body=b"".join(chunks);assert len(body)==packed_length(layout,int(q));parts.append(body)
    return parts

def deserialize_many(payloads,layout,device="cpu"):
    """Validate actual wire buffers, unpack on host and reconstruct in one batch."""
    qs=[struct.unpack_from("<4sHH",p)[2] for p in payloads]
    native=all(q==32 for q in qs)
    if any(q==32 for q in qs) and not native:raise ValueError("Mixed native/low-bit codec batch")
    data=np.empty((len(payloads),layout.size),np.float32 if native else np.uint8)
    low=np.zeros((len(payloads),len(layout.shapes)),np.float32);scale=np.ones_like(low)
    for i,(payload,q) in enumerate(zip(payloads,qs)):
        magic,count,_=struct.unpack_from("<4sHH",payload)
        if magic!=MAGIC or count!=len(layout.shapes) or q not in [1,2,4,8,32]:
            raise ValueError("Invalid tensor message")
        pos=8
        for j,(shape,a,b) in enumerate(zip(layout.shapes,layout.offsets[:-1],layout.offsets[1:])):
            ndim,_=struct.unpack_from("<BB",payload,pos);pos+=2
            actual=struct.unpack_from("<"+"I"*ndim,payload,pos);pos+=4*ndim
            if actual!=shape:raise ValueError("Tensor shape mismatch")
            low[i,j],scale[i,j]=struct.unpack_from("<ff",payload,pos);pos+=8
            length=4*(b-a) if native else ((b-a)*q+7)//8
            raw=payload[pos:pos+length];pos+=length
            data[i,a:b]=np.frombuffer(raw,"<f4") if native else unpack_codes(raw,q,b-a)
        if pos!=len(payload):raise ValueError("Trailing/short payload")
    values=torch.from_numpy(data).to(device)
    if native:return values
    values=values.float()
    lows=torch.from_numpy(low).to(device);scales=torch.from_numpy(scale).to(device)
    for j,(a,b) in enumerate(zip(layout.offsets[:-1],layout.offsets[1:])):
        values[:,a:b]=values[:,a:b]*scales[:,j,None]+lows[:,j,None]
    return values
