import cv2

img = cv2.imread("Street.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create(
    contrastThreshold=0.50,
    edgeThreshold=20,
)
kp = sift.detect(gray, None)
print(len(kp), "keypoint bulundu")

out = cv2.drawKeypoints(img, kp, None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv2.imwrite("Street_sift.png", out)