# patch_endplay_1215.py SRC DST : binary patch of CARLA 0.9.15 CarlaUE4-Linux-Shipping (BuildID 12cdff35da2c8067) for the
# sensor-dormancy crash (carla#9881). ASensor::EndPlay closes its stream through Stream's shared_ptr (this+0x240) without a
# check; after FActorSensorData::RecordActorData moved the stream out, that pointer is null and token_type::operator Token reads
# null+0x18 (route 11715, Town12). Patch = the EndPlay half of the fix proposed in #9881: when the pointer is null, skip
# the token/CloseStream block (+94..+143) and go on with the sensor-manager deregistration at +144 (unchanged).
#   EndPlay+94 (0x27d094e): mov 0x240(%r12),%rsi (8 bytes)  ->  jmp CAVE ; nop x3
#   CAVE (0x6386680, inside a 2,456-byte int3 run): mov 0x240(%r12),%rsi ; test %rsi,%rsi ; je EndPlay+144 ; jmp EndPlay+102
# After +144 the code reloads r14 and r15 before use and does not read the skipped stack temporaries (checked by disassembly).
import struct, sys
src, dst = sys.argv[1], sys.argv[2]
b = bytearray(open(src, 'rb').read())
TEXT_VA, TEXT_OFF = 0x26fa000, 0x24f9000          # PT_LOAD R+X
o = lambda va: va - TEXT_VA + TEXT_OFF
SITE, CAVE, RESUME, SKIP = 0x27d094e, 0x6386680, 0x27d0956, 0x27d0980
orig = bytes.fromhex('498bb42440020000' '4883c608')     # mov 0x240(%r12),%rsi ; add $0x8,%rsi
assert bytes(b[o(SITE):o(SITE) + 12]) == orig, b[o(SITE):o(SITE) + 12].hex()
assert bytes(b[o(SKIP):o(SKIP) + 4]) == bytes.fromhex('498b0424'), 'EndPlay+144 is not mov (%r12),%rax'
cave = bytearray(bytes.fromhex('498bb42440020000' '4885f6'))
cave += b'\x0f\x84' + struct.pack('<i', SKIP - (CAVE + len(cave) + 6))
cave += b'\xe9' + struct.pack('<i', RESUME - (CAVE + len(cave) + 5))
assert set(b[o(CAVE) - 16:o(CAVE) + len(cave) + 16]) == {0xcc}, 'cave is not int3 padding'
b[o(CAVE):o(CAVE) + len(cave)] = cave
b[o(SITE):o(SITE) + 8] = b'\xe9' + struct.pack('<i', CAVE - (SITE + 5)) + b'\x90\x90\x90'
open(dst, 'wb').write(b)
print('patched', len(cave), 'cave bytes; site', b[o(SITE):o(SITE) + 8].hex(), 'cave', cave.hex())
