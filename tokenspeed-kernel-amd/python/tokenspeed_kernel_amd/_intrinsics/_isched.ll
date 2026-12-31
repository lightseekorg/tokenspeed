; MIT License
;
; Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
;
; Permission is hereby granted, free of charge, to any person obtaining a copy
; of this software and associated documentation files (the "Software"), to deal
; in the Software without restriction, including without limitation the rights
; to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
; copies of the Software, and to permit persons to whom the Software is
; furnished to do so, subject to the following conditions:
;
; The above copyright notice and this permission notice shall be included in all
; copies or substantial portions of the Software.
;
; THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
; IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
; FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
; AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
; LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
; OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
; SOFTWARE.

; Instruction scheduling hints. Every function is named __tokenspeed_isched_*
; so that Triton links this file only into kernels calling one (_extern.py).

; sched_group_barrier(mask, size, 0): the next `size` instructions of class
; `mask` in the region above form one group (IGroupLP). The operands are
; immediates, so there is one function per (mask, size) pair in use.
declare void @llvm.amdgcn.sched.group.barrier(i32 immarg, i32 immarg, i32 immarg)

; One MFMA.
define i32 @__tokenspeed_isched_group_barrier_8_1() alwaysinline {
entry:
  call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 1, i32 0)
  ret i32 0
}

; Four VALU instructions.
define i32 @__tokenspeed_isched_group_barrier_2_4() alwaysinline {
entry:
  call void @llvm.amdgcn.sched.group.barrier(i32 2, i32 4, i32 0)
  ret i32 0
}

; Three VMEM instructions.
define i32 @__tokenspeed_isched_group_barrier_16_3() alwaysinline {
entry:
  call void @llvm.amdgcn.sched.group.barrier(i32 16, i32 3, i32 0)
  ret i32 0
}

; Two transcendental instructions.
define i32 @__tokenspeed_isched_group_barrier_1024_2() alwaysinline {
entry:
  call void @llvm.amdgcn.sched.group.barrier(i32 1024, i32 2, i32 0)
  ret i32 0
}

; One LDS read.
define i32 @__tokenspeed_isched_group_barrier_256_1() alwaysinline {
entry:
  call void @llvm.amdgcn.sched.group.barrier(i32 256, i32 1, i32 0)
  ret i32 0
}

; Keeps the block it is in whole (_extern.convergent_marker). Every class may
; cross the barrier, so it orders nothing and emits no instruction; it is here
; for its convergent attribute. The function needs the attribute too: LLVM's
; first passes run before the call is inlined.
declare void @llvm.amdgcn.sched.barrier(i32 immarg)

define i32 @__tokenspeed_isched_convergent_marker() convergent alwaysinline {
entry:
  call void @llvm.amdgcn.sched.barrier(i32 4095)
  ret i32 0
}
