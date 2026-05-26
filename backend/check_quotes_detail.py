with open('services/image_detector.py','rb') as f:
    lines = f.readlines()

for i, line in enumerate(lines,1):
    if b'"""' in line:
        print(f"Line {i}: count={line.count(b'"""')} repr={line[:200]!r}")
