from PIL import Image

img = Image.open("output/page_1.png").convert("L")

# Ngưỡng: pixel < 200 thành đen, còn lại thành trắng
bw = img.point(lambda p: 0 if p < 210 else 255, mode="1")

bw.save("output/output.png")