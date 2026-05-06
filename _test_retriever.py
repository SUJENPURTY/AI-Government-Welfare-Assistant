import sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
os.chdir(r"c:\Users\sujen\OneDrive\Desktop\Bikash_project\Welfare-Voice-Agent")

from tools.retriever import search_schemes

def run(q, k=3):
    t = time.time()
    r = search_schemes(q, top_k=k)
    ids = [x["scheme_id"] for x in r]
    print(f"  query='{q}' -> {ids} ({time.time()-t:.2f}s)")
    return r

print("\n=== RETRIEVER TESTS ===")
run("छात्रवृत्ति चाहिए")
run("घर बनाने की योजना")
run("किसान मदद")
run("स्वास्थ्य बीमा")
run("बेरोजगार नौकरी")
print("=== DONE ===")
