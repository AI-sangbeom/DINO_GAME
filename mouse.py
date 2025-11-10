from pynput import mouse

def on_move(x, y):
    print(f"Mouse moved to ({x}, {y})")

# 마우스 리스너 시작
with mouse.Listener(on_move=on_move) as listener:
    listener.join()