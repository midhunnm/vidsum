person_path = "C:\\Users\\97155\\OneDrive\\Desktop\\11\\a.jpg"
garment_path = "C:\\Users\\97155\\OneDrive\\Desktop\\11\\coat.png"

from gradio_client import Client, file

client = Client("N")

result = client.predict(
    dict={
        "background": file(person_path),
        "layers": [],
        "composite": None
    },
    garm_img=file(garment_path),
    garment_des="",
    is_checked=True,
    is_checked_crop=False,
    denoise_steps=30,
    seed=42,
    api_name="/tryon"
)

print(result)

output_url = result
print("Output image URL:", output_url[0])

from PIL import Image

img1 = Image.open(person_path)
img2 = Image.open(garment_path)
img3 = Image.open(output_url[0])

size = 400
imgs = [img.resize((size, size)) for img in [img1, img2, img3]]

combined = Image.new("RGB", (size * 2, size * 2), "white")
combined.paste(imgs[0], (0, 0))
combined.paste(imgs[1], (size, 0))
combined.paste(imgs[2], (0, size))

combined.save("grid_result.jpg")
combined.show()