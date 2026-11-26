"""Creates simple sample clothing pictures (drawn with Pillow) in static/sample_images
so the system can be tested without any dataset. File names contain keywords,
which the demo fallback uses until the real model is trained."""
from PIL import Image, ImageDraw
import os
OUT = os.path.join(os.path.dirname(__file__), "static", "sample_images")
os.makedirs(OUT, exist_ok=True)

def canvas(): 
    im = Image.new("RGB", (400, 400), (245, 245, 245)); return im, ImageDraw.Draw(im)

def tshirt(color, name, stripes=False):
    im, d = canvas()
    d.polygon([(120,80),(160,60),(240,60),(280,80),(350,150),(310,190),(280,160),(280,340),(120,340),(120,160),(90,190),(50,150)], fill=color)
    if stripes:
        for y in range(90, 340, 24): d.rectangle([120,y,280,y+8], fill=(255,255,255))
    im.save(f"{OUT}/{name}")

def jeans(color, name):
    im, d = canvas()
    d.polygon([(130,40),(270,40),(290,360),(215,360),(200,150),(185,360),(110,360)], fill=color)
    im.save(f"{OUT}/{name}")

def jacket(color, name):
    im, d = canvas()
    d.polygon([(110,60),(170,50),(200,90),(230,50),(290,60),(360,200),(320,230),(290,190),(290,350),(110,350),(110,190),(80,230),(40,200)], fill=color)
    d.line([(200,90),(200,350)], fill=(0,0,0), width=4)
    im.save(f"{OUT}/{name}")

def shoe(color, name):
    im, d = canvas()
    d.polygon([(50,250),(60,150),(150,150),(190,200),(340,230),(360,290),(50,290)], fill=color)
    d.rectangle([50,290,360,315], fill=(40,40,40))
    im.save(f"{OUT}/{name}")

tshirt((200,30,40), "red_tshirt.jpg")
tshirt((40,80,200), "blue_striped_tshirt.jpg", stripes=True)
tshirt((240,240,240), "white_shirt.jpg")
jeans((40,80,170), "blue_jeans.jpg")
jeans((25,25,25), "black_pants.jpg")
jacket((110,70,40), "brown_jacket.jpg")
jacket((20,30,90), "navy_coat.jpg")
shoe((240,240,240), "white_sneakers.jpg")
shoe((25,25,25), "black_shoes.jpg")
print("Sample images created in", OUT)
