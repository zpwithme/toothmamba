from loader import loadBin
import sys

if len(sys.argv) < 2:
    print("用法: python check_bin.py <model.bin>")
    sys.exit(1)

fileBin = sys.argv[1]
group = loadBin(fileBin)

print(f"文件: {fileBin}")
print(f"总共有 {len(group)} 个网格\n")

for i, (name, v, f) in enumerate(group):
    print(f"[{i}] 名称: '{name}', 顶点数: {len(v)}, 面数: {len(f)}")
