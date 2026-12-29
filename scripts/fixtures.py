"""Generate a tiny deterministic generic recurrent parser fixture (not a chat model)."""
from pathlib import Path
import struct
v,h=49,4
payload=bytearray()
for rows,cols in [(3*h,v),(3*h,h),(v,h)]:
    for r in range(rows):
        payload+=struct.pack("<Ii",4096,(r%7-3)*32)
        payload+=bytes((r*17+c*13)%255 for c in range(cols))
Path("src/test_model.zinn").write_bytes(struct.pack("<4sHBBHHI16x",b"ZNR1",1,1,8,v,h,len(payload))+payload)
