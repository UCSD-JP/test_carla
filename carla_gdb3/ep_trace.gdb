# ep_trace.gdb (12-15): instruction-level trace of every ASensor::EndPlay call in the EndPlay-patched CARLA 0.9.15
# (carla0915_p1, analysis/patch_endplay_1215.py). Loaded by carla_gdb3/CarlaUE4.sh when B2D_EP_TRACE=1. dprintf = print and go on
# (no stop). One line at the function entry, at the patched site, at every instruction of the cave, at both targets the cave
# can jump to, at the CloseStream call and at the ret; analysis/ep_trace_check_1215.py reads the lines from carla.log.
dprintf *0x27d08f0,"B2D_EP enter thr=%d this=%lx vt=%lx rsp=%lx rbx=%lx rbp=%lx r12=%lx r13=%lx r14=%lx r15=%lx\n",$_thread,$rdi,*(unsigned long*)$rdi,$rsp,$rbx,$rbp,$r12,$r13,$r14,$r15
dprintf *0x27d094e,"B2D_EP site thr=%d r12=%lx ptr=%lx\n",$_thread,$r12,*(unsigned long*)($r12+0x240)
dprintf *0x6386688,"B2D_EP cave_test thr=%d rsi=%lx\n",$_thread,$rsi
dprintf *0x638668b,"B2D_EP cave_je thr=%d rsi=%lx zf=%d\n",$_thread,$rsi,(((int)$eflags)>>6)&1
dprintf *0x6386691,"B2D_EP cave_jmp thr=%d\n",$_thread
dprintf *0x27d0956,"B2D_EP at102 thr=%d rsi=%lx\n",$_thread,$rsi
dprintf *0x27d097b,"B2D_EP closestream thr=%d stream_id=%u\n",$_thread,$esi
dprintf *0x27d0980,"B2D_EP at144 thr=%d r12=%lx rsp=%lx\n",$_thread,$r12,$rsp
dprintf *0x27d0aa5,"B2D_EP ret thr=%d rsp=%lx rbx=%lx rbp=%lx r12=%lx r13=%lx r14=%lx r15=%lx\n",$_thread,$rsp,$rbx,$rbp,$r12,$r13,$r14,$r15
