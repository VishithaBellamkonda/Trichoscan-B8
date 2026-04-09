import sys, os, traceback
sys.path.insert(0, "D:/hair")
os.chdir("D:/hair")

logf = open("D:/hair/test_output2.txt", "w", encoding="utf-8")

try:
    from app import analyse
    from PIL import Image
    import numpy as np
    img = np.array(Image.open("d:/hair/dataset/scalp/oily/sebaceous-adenoma-2.jpg"))
    result = analyse(img)
    logf.write("=== SUCCESS ===\n")
    logf.write(f"HTML length: {len(result[0]) if result[0] else 0}\n")
    logf.write(f"Chart1: {result[1] is not None}\n")
    logf.write(f"Chart2: {result[2] is not None}\n")
    logf.write(f"Chart3: {result[3] is not None}\n")
except Exception as e:
    logf.write("=== FULL TRACEBACK ===\n")
    traceback.print_exc(file=logf)
    logf.write(f"\nError type: {type(e).__name__}\n")
    logf.write(f"Error msg: {str(e)}\n")
    logf.write("=== END ===\n")
finally:
    logf.close()
    with open("D:/hair/test_output2.txt", "r", encoding="utf-8") as f:
        print(f.read())
