"""Test the Gradio app's analyse endpoint via API client."""
import sys
sys.path.insert(0, "D:/hair")

from gradio_client import Client

try:
    c = Client("http://localhost:7860")
    # Get API info
    api = c.view_api(print_info=False)
    print("API endpoints available")
    
    # Try the predict/analyse endpoint
    result = c.predict(
        "d:/hair/dataset/scalp/oily/sebaceous-adenoma-2.jpg",
    )
    print("=== ANALYSIS RESULT ===")
    if isinstance(result, tuple):
        print(f"Number of outputs: {len(result)}")
        for i, r in enumerate(result):
            if isinstance(r, str):
                print(f"Output {i}: HTML ({len(r)} chars)")
                print(f"  Preview: {r[:150]}...")
            elif r is None:
                print(f"Output {i}: None")
            else:
                print(f"Output {i}: {type(r).__name__}")
    else:
        print(f"Result type: {type(result)}")
        print(f"Result: {result}")
    print("=== SUCCESS ===")
except Exception as e:
    print(f"=== ERROR: {type(e).__name__}: {e} ===")
    import traceback
    traceback.print_exc()
