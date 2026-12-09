"""Print class lists, image counts, versions and licence for Roboflow Universe projects (key from env, never printed)."""
import json, os, sys, urllib.request

def api_key():
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key and sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            key = winreg.QueryValueEx(k, "ROBOFLOW_API_KEY")[0]
    return key

key = api_key()
for slug in sys.argv[1:]:
    try:
        with urllib.request.urlopen(f"https://api.roboflow.com/{slug}?api_key={key}", timeout=30) as r:
            d = json.load(r)
        p = d.get("project", {})
        vers = [(v["id"].split("/")[-1], v.get("images"), (v.get("splits") or {})) for v in d.get("versions", [])]
        print(f"== {slug} | type={p.get('type')} images={p.get('images')} license={p.get('license')}")
        print("   classes:", p.get("classes"))
        print("   versions:", vers[:6])
    except Exception as e:
        print(f"== {slug} ERROR {str(e)[:100]}")
