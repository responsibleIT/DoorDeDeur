import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import cv2
import os
os.environ['OPENCV_LOG_LEVEL'] = 'DEBUG'


# Load the image
image_path = 'img/P1CamLeftTypCZTG.jpg'
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# List to store the coordinates
points = []

def onclick(event):
    if event.xdata is not None and event.ydata is not None:
        x, y = int(event.xdata), int(event.ydata)
        points.append((x, y))
        print(f'Point selected: ({x}, {y})')
        ax.plot(x, y, 'ro')
        fig.canvas.draw()

def reset(event):
    global points
    points = []
    print("Points reset.")
    ax.clear()
    ax.imshow(image)
    fig.canvas.draw()

# Display the image
fig, ax = plt.subplots()
ax.imshow(image)

# Connect the click event to the onclick function
cid = fig.canvas.mpl_connect('button_press_event', onclick)

# Add a reset button
reset_ax = plt.axes([0.0, 0.0, 0.1, 0.075])
reset_button = plt.Button(reset_ax, 'Reset')
reset_button.on_clicked(reset)

plt.show()
