import cv2
import os
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time
#variables
main_height, main_width=1280,720
offset=20#to the whole handmake IMAGE CROP lil bit bigger and to capture 

img_size=300#as we require same image dimension for every image in the dataset
cap=cv2.VideoCapture(0)
cap.set(3,main_height)
cap.set(4,main_width)

detector=HandDetector(detectionCon=0.8,maxHands=1)

folder="DATASET/D"
counter=0
while (True):
    success,img=cap.read()
    #img=cv2.flip(img,1)
    hands,img=detector.findHands(img)
    if hands:
        hand=hands[0]
        x,y,w,h=hand['bbox']#dimension of the box gtom list of lost result"hands"
        #print(hand,x,y,w,h)
        imgCrop=img[y-offset:y+h+offset,x-offset:x+w+offset]

        #Overlaying image or filling the white background to unnecessary space
        imgWhite=np.ones((img_size,img_size,3),np.uint8)*255
        imgCrop_shape=imgCrop.shape
        #now we to overlay perfectly we will check if the height>width or
        #width>height we will stretch the height or width to 300 and the we will calculate
        #hoe much the wisth or height need to be stretched so that i matchup with the
        #corresponding stretching of height or width

        aspect_Ratio=h/w
        if aspect_Ratio>1:
            k=img_size/h
            cal_width=math.ceil(k*w)
            img_resize=cv2.resize(imgCrop,(cal_width,img_size))
            img_resize_shape=img_resize.shape
            width_gap=math.ceil((img_size-cal_width)/2)
            imgWhite[:,width_gap:width_gap+cal_width]=img_resize  
        else:
            k=img_size/w
            cal_height=math.ceil(k*h)
            img_resize=cv2.resize(imgCrop,(img_size,cal_height))
            img_resize_shape=img_resize.shape
            height_gap=math.ceil((img_size-cal_height)/2)
            imgWhite[height_gap:height_gap+cal_height,:]=img_resize  

        cv2.imshow("IMAGE CROP",imgCrop)
        cv2.imshow("IMAGE WHITE",imgWhite)

    cv2.imshow("IMAGE",img)

    key = cv2.waitKey(1)# Wait for a key press for 1 millisecond
    if key ==ord('q'):
        break
    if key==ord('s'):
        counter+=1
        cv2.imwrite(f'{folder}/Image_{time.time()}.jpg',imgWhite)
        print(counter)