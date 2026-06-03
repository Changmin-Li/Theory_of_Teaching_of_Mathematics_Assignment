import os
import glob
from matplotlib import font_manager as fm
import matplotlib
import matplotlib.pyplot as plt


def register_first_font_in_fonts():
    font_dir = os.path.join(os.path.dirname(__file__), "..", "fonts")
    font_dir = os.path.abspath(font_dir)
    font_files = []
    for pattern in ("*.ttf", "*.otf"):
        font_files.extend(glob.glob(os.path.join(font_dir, pattern)))

    if not font_files:
        print("No font files found in:", font_dir)
        return None

    font_path = font_files[0]
    fm.fontManager.addfont(font_path)
    prop = fm.FontProperties(fname=font_path)
    font_name = prop.get_name()
    matplotlib.rcParams['font.family'] = font_name
    matplotlib.rcParams['font.sans-serif'] = [font_name]
    matplotlib.rcParams['axes.unicode_minus'] = False
    print("Registered font:", font_name, "->", font_path)
    return font_name


def draw_sample_plot(out_path="tests/font_test.png"):
    font_name = register_first_font_in_fonts()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot([0, 1, 2], [0, 1, 0], marker='o')
    ax.set_title('한글 테스트: 폰트 렌더링 확인')
    ax.set_xlabel('X축')
    ax.set_ylabel('Y축')
    ax.grid(True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    print('Saved sample plot to', out_path)


if __name__ == '__main__':
    out = os.path.join(os.path.dirname(__file__), 'font_test.png')
    draw_sample_plot(out_path=out)
