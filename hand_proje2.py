import cv2
import mediapipe as mp
import pygame
from OpenGL.GL import *
from OpenGL.GLU import *
import numpy as np
import math

# -------- MEDIAPIPE --------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# -------- OPENGL --------
pygame.init()
display = (1280, 720)
pygame.display.set_mode(display, pygame.DOUBLEBUF | pygame.OPENGL)

glMatrixMode(GL_PROJECTION)
glLoadIdentity()
gluPerspective(45, display[0]/display[1], 0.1, 100)

glMatrixMode(GL_MODELVIEW)
glEnable(GL_DEPTH_TEST)
glEnable(GL_BLEND)
glBlendFunc(GL_SRC_ALPHA, GL_ONE)
glClearColor(0,0,0,1)
glPointSize(2)

# -------- SATURN --------
planet, ring = [], []

for _ in range(4000):
    t = np.random.uniform(0, 2*math.pi)
    p = np.random.uniform(0, math.pi)
    r = 2
    planet.append((r*math.sin(p)*math.cos(t),
                   r*math.cos(p),
                   r*math.sin(p)*math.sin(t)))

for _ in range(3000):
    a = np.random.uniform(0, 2*math.pi)
    r = np.random.uniform(2.8, 3.6)
    ring.append((r*math.cos(a),
                 np.random.uniform(-0.05,0.05),
                 r*math.sin(a)))

# -------- STATE --------
yaw, pitch = 0.0, 0.0
BASE_ZOOM = -10
zoom = BASE_ZOOM
MAX_ZOOM = -5

prev_x = prev_y = prev_z = None
smooth = 0.85

# -------- HELPERS --------
def pinch(lm, w, h):
    dx = (lm[4].x - lm[8].x) * w
    dy = (lm[4].y - lm[8].y) * h
    return math.sqrt(dx*dx+dy*dy)/math.sqrt(w*w+h*h)

clock = pygame.time.Clock()

# -------- LOOP --------
while True:
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            quit()

    ret, frame = cap.read()
    if not ret: continue

    frame = cv2.flip(frame,1)
    h,w,_ = frame.shape
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if res.multi_hand_landmarks:
        lm = res.multi_hand_landmarks[0].landmark
        open_hand = pinch(lm,w,h) > 0.110

        x = lm[0].x
        y = lm[0].y
        z = lm[0].z

        if prev_x is not None:
            dx = x - prev_x
            dy = y - prev_y
            dz = z - prev_z

            if open_hand:
                yaw += dx * 300
                pitch += dy * 300
            else:
                zoom += dz * 10
                zoom = max(MAX_ZOOM, min(BASE_ZOOM, zoom))

        prev_x = x
        prev_y = y
        prev_z = z

    # -------- DRAW --------
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()
    glTranslatef(0,0,zoom)
    glRotatef(pitch,1,0,0)
    glRotatef(yaw,0,1,0)

    glBegin(GL_POINTS)
    for x,y,z in planet:
        glColor4f(1,0.6,0.2,0.9)
        glVertex3f(x,y,z)
    glEnd()

    glBegin(GL_POINTS)
    for x,y,z in ring:
        glColor4f(1,0.8,0.4,0.7)
        glVertex3f(x,y,z)
    glEnd()

    pygame.display.flip()
    clock.tick(60)
