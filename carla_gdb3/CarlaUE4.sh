#!/bin/bash
# carla_gdb3 (12-15): same as carla_gdb2 but runs the EndPlay-patched binary of carla0915_p1 (analysis/patch_endplay_1215.py, carla#9881).
# CARLA 0.9.15 under gdb, copy of carla_gdb/CarlaUE4.sh with 30 frames per thread (12-13, task #22; CARLA_GDB=2 in cbat_w3.sh).
# An rt60 death (GameThread timed out waiting for RenderThread) ends in a deliberate Signal 11 on the GameThread, so the
# per-thread stacks show where the RenderThread waited. Was (carla_gdb): window 2, CARLA_GDB=1 in cbat_w2.sh. Same binary and arguments as
# carla0915/CarlaUE4.sh. On a fatal signal gdb writes the stack of every thread into stdout (= the worker's carla.log)
# between B2D_GDB_BT_BEGIN / B2D_GDB_BT_END, then passes the signal on, so CARLA's own crash handler still prints
# "Signal 11" and dies as before (the driver's crash detection is unchanged). --readnever: no debug info is loaded at start
# (light, fast start); the addresses are resolved afterwards with CarlaUE4-Linux-Shipping.debug by carla_bt.py.
# Before the stacks (12-11, jp): the fault address (si_addr), the general registers and the instructions at the faulting pc,
# so that a death in FPackedUniformBuffers::Init (movslq 0x48(%rsi)) shows whether the shader header pointer was null.
# B2D_EP_TRACE=1 (12-15): also load ep_trace.gdb = one line per instruction of the patched site and cave in every ASensor::EndPlay call.
BIN=/data/users/jinpyo/b2d/carla0915_p1/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping
chmod +x "$BIN" 2>/dev/null
exec /data/users/jinpyo/conda_envs/gdb/bin/gdb -q -nx -batch --readnever \
  -ex "set pagination off" -ex "set confirm off" -ex "set print thread-events off" -ex "set print inferior-events off" \
  -ex "handle SIGPIPE SIGUSR1 SIGUSR2 SIGCHLD SIGALRM SIGHUP SIGTERM nostop noprint pass" \
  -ex "handle SIG32 SIG33 SIG34 SIG35 SIG36 SIG37 SIG38 SIG39 SIG40 nostop noprint pass" \
  ${B2D_EP_TRACE:+-x /data/users/jinpyo/b2d/carla_gdb3/ep_trace.gdb} \
  -ex "run" \
  -ex "echo B2D_GDB_BT_BEGIN\n" -ex "info program" \
  -ex "p \$_siginfo.si_signo" -ex "p \$_siginfo._sifields._sigfault.si_addr" -ex "info registers" -ex "x/6i \$pc" -ex "bt 40" -ex "thread apply all bt 30" -ex "echo B2D_GDB_BT_END\n" \
  -ex "signal SIGSEGV" \
  --args "$BIN" CarlaUE4 "$@"
