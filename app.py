"""
Стартиране:
    python app.py        -> програмата пита за езика
    python app.py bg     -> направо български
    python app.py en     -> направо английски

Управление:
    ляв бутон на мишката  — рисуване
    Space или C           — изчистване
    Esc или Q             — изход
"""

import sys

import cv2
import keras
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config

CANVAS_SIZE = 400        # платното за рисуване е 400 x 400 пиксела
PANEL_WIDTH = 300        # панелът с резултатите вдясно
BRUSH_THICKNESS = 18
WINDOW_NAME = "Handwritten letter recognition"

FONT_CANDIDATES = ["arial.ttf", "Arial.ttf", "DejaVuSans.ttf"]


# ---------------------------------------------------------------------------
# Избор на език
# ---------------------------------------------------------------------------
def choose_language():
    """Връща "en" или "bg" — от командния ред или като пита потребителя."""
    if len(sys.argv) > 1:
        code = sys.argv[1]
    else:
        code = input("Изберете език — en (английски) или bg (български): ")

    code = code.strip().lower()
    if code not in config.LANGUAGES:
        print("Непознат език. Напишете en или bg.")
        sys.exit(1)
    return code
# ---------------------------------------------------------------------------
# Подготовка на нарисуваната буква за мрежата
# ---------------------------------------------------------------------------
def preprocess_drawing(canvas, letter_size):
    """
    Превръща платното 400x400 в изображение 28x28, което прилича на
    изображенията от обучаващите данни.

    Стъпки:
      1) изрязваме само областта, в която има нарисувано;
      2) допълваме я до квадрат, за да не се сплеска буквата;
      3) смаляваме квадрата до letter_size x letter_size пиксела;
      4) поставяме го в центъра на черно изображение 28x28;
      5) мащабираме пикселите от 0..255 към 0..1.

    Връща (вход за мрежата с форма (1, 28, 28, 1), изображението 28x28)
    или (None, None), ако платното е празно.
    """
    # 1) Координатите на всички нарисувани (ненулеви) пиксели.
    rows, cols = np.nonzero(canvas)
    if len(rows) == 0:
        return None, None
    letter = canvas[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    # 2) Квадрат със страна = по-голямата от височината и ширината.
    height, width = letter.shape
    side = max(height, width)
    square = np.zeros((side, side), dtype=np.uint8)
    top = (side - height) // 2
    left = (side - width) // 2
    square[top:top + height, left:left + width] = letter

    # 3) Смаляване. INTER_AREA усреднява пикселите и дава меки сиви
    #    краища — както при изображенията в EMNIST и CMNIST.
    small = cv2.resize(square, (letter_size, letter_size), interpolation=cv2.INTER_AREA)

    # 4) Поставяне в центъра на черно изображение 28x28.
    image_28 = np.zeros((config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.uint8)
    offset = (config.IMAGE_SIZE - letter_size) // 2
    image_28[offset:offset + letter_size, offset:offset + letter_size] = small

    # 5) Форма (1 изображение, 28, 28, 1 канал) и стойности от 0 до 1.
    network_input = image_28.astype("float32").reshape(1, 28, 28, 1) / 255.0
    return network_input, image_28


def recognize_letter(model, network_input, letters, top=3):
    """Връща списък с трите най-вероятни букви: [(буква, вероятност), ...]."""
    probabilities = model.predict(network_input, verbose=0)[0]
    best_indices = np.argsort(probabilities)[::-1][:top]  # индексите, сортирани по вероятност
    return [(letters[i], float(probabilities[i])) for i in best_indices]
# ---------------------------------------------------------------------------
# Рисуване на панела с резултатите
# ---------------------------------------------------------------------------
def load_font(size):
    """Зарежда първия намерен шрифт с кирилица."""
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def draw_panel(language_name, predictions, image_28, fonts):
    """
    Рисува десния панел: език, разпознатата буква, топ 3 с вероятности
    и изображението 28x28, което реално влиза в мрежата.
    Връща го като изображение за OpenCV (цветове BGR).
    """
    white, gray, green = (235, 235, 235), (150, 150, 150), (90, 200, 120)
    panel = Image.new("RGB", (PANEL_WIDTH, CANVAS_SIZE), (35, 35, 35))
    draw = ImageDraw.Draw(panel)

    draw.text((15, 12), f"Език: {language_name}", font=fonts["small"], fill=gray)

    if predictions:
        best_letter, best_probability = predictions[0]
        draw.text((15, 35), best_letter, font=fonts["big"], fill=green)
        draw.text((110, 70), f"{best_probability:.0%}", font=fonts["medium"], fill=white)

        # Топ 3 с ленти, дълги колкото е вероятността.
        for place, (letter, probability) in enumerate(predictions):
            y = 135 + place * 32
            draw.text((15, y), letter, font=fonts["small"], fill=white)
            draw.rectangle([45, y + 4, 45 + int(170 * probability), y + 20], fill=green)
            draw.text((222, y), f"{probability:.1%}", font=fonts["small"], fill=white)
    else:
        draw.text((15, 60), "Нарисувайте буква", font=fonts["medium"], fill=white)

    # Какво "вижда" мрежата: изображението 28x28, уголемено 3 пъти.
    if image_28 is not None:
        preview = Image.fromarray(image_28).resize((84, 84), Image.NEAREST)
        panel.paste(preview, (15, 245))
        draw.text((112, 260), "Това вижда\nмрежата\n(28 x 28)", font=fonts["small"], fill=gray)

    draw.text((15, 350), "Space/C – изчисти\nEsc/Q – изход", font=fonts["small"], fill=gray)

    # PIL пази цветовете като RGB, а OpenCV — като BGR.
    return cv2.cvtColor(np.array(panel), cv2.COLOR_RGB2BGR)
# ---------------------------------------------------------------------------
# Самото приложение
# ---------------------------------------------------------------------------
class DrawingApp:
    """Пази състоянието на приложението: платното, мрежата и последния резултат."""

    def __init__(self, language_code):
        language = config.LANGUAGES[language_code]
        self.language_name = language["name"]
        self.letters = language["letters"]
        self.letter_size = language["letter_size"]

        if not language["model_path"].exists():
            print(f"Няма обучена мрежа: {language['model_path']}")
            print("Първо пуснете train_english.py или train_bulgarian.py.")
            sys.exit(1)
        print(f"Зареждане на модела {language['model_path']} ...")
        self.model = keras.models.load_model(language["model_path"])

        # Платното: черен фон (0), рисуваме с бяло (255) — като в EMNIST.
        self.canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
        self.is_drawing = False
        self.last_point = None
        self.predictions = []
        self.image_28 = None

        self.fonts = {"small": load_font(18), "medium": load_font(26), "big": load_font(80)}
        self.update_panel()

    def update_panel(self):
        """Прерисува панела — само когато има нов резултат, не на всеки кадър."""
        self.panel = draw_panel(self.language_name, self.predictions, self.image_28, self.fonts)

    def on_mouse(self, event, x, y, flags, param):
        """
        OpenCV извиква тази функция при всяко събитие от мишката.
        Идея: при движение с натиснат бутон свързваме предишната
        точка с текущата с дебела линия — така се получава непрекъсната следа.
        """
        if event == cv2.EVENT_LBUTTONDOWN and x < CANVAS_SIZE:
            self.is_drawing = True
            self.last_point = (x, y)
            cv2.circle(self.canvas, (x, y), BRUSH_THICKNESS // 2, 255, -1)  # точка при клик

        elif event == cv2.EVENT_MOUSEMOVE and self.is_drawing:
            cv2.line(self.canvas, self.last_point, (x, y), 255, BRUSH_THICKNESS, cv2.LINE_AA)
            self.last_point = (x, y)

        elif event == cv2.EVENT_LBUTTONUP and self.is_drawing:
            # Щом потребителят пусне бутона, разпознаваме буквата.
            self.is_drawing = False
            self.recognize()

    def recognize(self):
        network_input, self.image_28 = preprocess_drawing(self.canvas, self.letter_size)
        if network_input is None:
            self.predictions = []
        else:
            self.predictions = recognize_letter(self.model, network_input, self.letters)
            best_letter, best_probability = self.predictions[0]
            print(f"Разпозната буква: {best_letter} ({best_probability:.1%})")
        self.update_panel()

    def clear(self):
        self.canvas[:] = 0
        self.predictions = []
        self.image_28 = None
        self.update_panel()

    def window_image(self):
        """Слепва платното (вляво) и панела (вдясно) в една картина."""
        canvas_bgr = cv2.cvtColor(self.canvas, cv2.COLOR_GRAY2BGR)
        return np.hstack([canvas_bgr, self.panel])

    def run(self):
        cv2.namedWindow(WINDOW_NAME)
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse)

        while True:
            cv2.imshow(WINDOW_NAME, self.window_image())
            key = cv2.waitKey(20) & 0xFF   # чакаме 20 ms за натиснат клавиш

            if key in (27, ord("q")):           # Esc или Q -> изход
                break
            if key in (ord(" "), ord("c")):     # Space или C -> изчистване
                self.clear()
            # Ако прозорецът е затворен с X, също излизаме.
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = DrawingApp(choose_language())
    app.run()