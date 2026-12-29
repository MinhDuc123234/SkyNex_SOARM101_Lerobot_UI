import sys, tkinter as tk
from tkinter import filedialog
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
english=sys.argv[2:]==["en"]
root=tk.Tk()
root.withdraw()
root.attributes("-topmost",True)
try:
    kw={"parent":root,"initialdir":str(Path.home()/"Downloads")}
    result=filedialog.askdirectory(title="Choose a model folder" if english else "Chọn thư mục model",**kw) if sys.argv[1]=="folder" else filedialog.askopenfilename(title="Choose a model ZIP" if english else "Chọn ZIP model",filetypes=[("ZIP", "*.zip")],**kw)
    print(result or "")
finally: root.destroy()
