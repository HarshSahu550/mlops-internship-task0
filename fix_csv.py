with open('data.csv', 'r') as f:
    content = f.read()

lines = content.strip().split('\n')
cleaned = '\n'.join(line.strip('"') for line in lines)

with open('data.csv', 'w') as f:
    f.write(cleaned)

print("CSV fixed! First 200 chars:")
print(repr(cleaned[:200]))