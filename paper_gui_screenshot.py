"""보충 그림 S1(정합 GUI 화면) 다시 찍기 - 영어 화면, 점 중심 검출 방식 선택, 수동 추가 1개
사용 예) python paper_gui_screenshot.py --folder "D:/data/C6/medial" --out "<논문 폴더>/figures/supplement/S1a_mapping_gui.png"
  --folder : 부위 폴더 (폴더 경로가 화면에 그대로 나오므로 개인 정보가 없는 짧은 경로를 쓴다)
  --index  : 화면에 띄울 사진 번호 (1부터), --method : component | peak
창을 화면 왼쪽 위에 띄워 정합을 실행하고, 끝나면 창 영역만 캡처해 저장한 뒤 닫는다.
정합 결과 폴더(<폴더>_registered)가 함께 만들어진다.
"""
import os
import sys
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--folder", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--index", type=int, default=4)
ap.add_argument("--method", default="peak", choices=("component", "peak"))
A = ap.parse_args()
sys.argv = [sys.argv[0], "--lang", "en"]          # limb_i18n 는 import 할 때 언어를 정한다

import tkinter as tk
from tkinter import ttk
from PIL import ImageGrab
import limb_mapping as LM
import limb_mapping_gui as G


class Ev:
    pass


def main():
    root = tk.Tk()
    try:
        root.tk.call("tk", "scaling", 1.2)
    except tk.TclError:
        pass
    ttk.Style().theme_use("vista" if "vista" in ttk.Style().theme_names() else "clam")
    app = G.App(root)
    root.geometry("1500x950+0+0")
    root.attributes("-topmost", True)
    folder = os.path.normpath(A.folder)
    G.filedialog.askdirectory = lambda **k: folder
    app.choose_folder()
    app.run_registration()

    def click(button, x, y):
        e = Ev()
        e.inaxes, e.button, e.xdata, e.ydata = app.ax_dot, button, x, y
        app.on_click_dots(e)

    def after_registration():
        if app.busy or not app.names:
            root.after(300, after_registration)
            return
        app.show(min(A.index, len(app.names)) - 1, fresh=True)
        app.var_method.set(A.method)
        app.change_method()
        app.redraw_dots()
        # 수동 수정 예: 검출된 점 하나를 지운 뒤(오른쪽 클릭) 같은 곳을 다시 추가(왼쪽 클릭) -> 'manual' 점 1개
        dots = app.detect_current()[4]
        if dots:
            d = max(dots, key=lambda q: q["mean_blue_index"])
            click(3, d["x_tpl"], d["y_tpl"])
            click(1, d["x_tpl"], d["y_tpl"])
        root.after(1500, grab)

    def grab():
        root.update()
        x, y = root.winfo_rootx(), root.winfo_rooty()
        w, h = root.winfo_width(), root.winfo_height()
        img = ImageGrab.grab(bbox=(x, y, x + w, y + h), all_screens=True)
        os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
        img.save(A.out)
        print("saved", A.out, img.size)
        root.destroy()

    root.after(500, after_registration)
    root.mainloop()


if __name__ == "__main__":
    main()
