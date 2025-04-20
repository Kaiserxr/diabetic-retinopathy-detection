"""Local website: upload a retinal image and see the model's prediction."""
import cv2
import numpy as np
from flask import Flask, render_template, request

from predict import Screener

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
screener = Screener()


@app.route("/", methods=["GET", "POST"])
def index():
    results = error = None
    if request.method == "POST":
        upload = request.files.get("image")
        data = upload.read() if upload else b""
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if image is None:
            error = "Please choose a valid PNG or JPEG image."
        else:
            results = screener.predict(image)
    return render_template("index.html", results=results, error=error)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
