with open('services/image_detector.py', 'rb') as f:
    content = f.read()

# Count triple double quotes
triple_dquotes = content.count(b'"""')
print(f'Triple double quotes count: {triple_dquotes} (even={triple_dquotes % 2 == 0})')

# List line numbers where triple quotes appear
lines = content.split(b'\n')
for i, line in enumerate(lines, 1):
    if b'"""' in line:
        print(f'Line {i}: {line.decode(errors="ignore")[:80]}')
