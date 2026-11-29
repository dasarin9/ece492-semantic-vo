import cv2
import numpy as np
import os

# Setup paths
SEQUENCE = "00"
IMAGE_DIR = f"dataset/sequences/{SEQUENCE}/image_2"
POSE_OUT = f"orb_trajectory_{SEQUENCE}.txt"

# Initialize ORB and Matcher
orb = cv2.ORB_create(nfeatures=3000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

img_paths = sorted(os.listdir(IMAGE_DIR))

# Standard KITTI Camera Intrinsic Parameters (Seq 00-02)
focal = 718.856
pp = (607.1928, 185.2157)

# Initialize starting absolute trajectory (Identity rotation, Zero translation)
cur_R = np.eye(3, dtype=np.float64)
cur_t = np.zeros((3, 1), dtype=np.float64)

# Open text file to save the trajectory
with open(POSE_OUT, 'w') as f:
    # Write initial frame pose
    pose_flat = np.hstack((cur_R, cur_t)).flatten()
    f.write(" ".join([str(x) for x in pose_flat]) + "\n")

    # Read the first image to start the chain
    prev_img = cv2.imread(os.path.join(IMAGE_DIR, img_paths[0]), 0)
    kp_prev, des_prev = orb.detectAndCompute(prev_img, None)

    print(f"Starting processing for {len(img_paths)} frames...")

    for i in range(1, len(img_paths)):
        curr_img = cv2.imread(os.path.join(IMAGE_DIR, img_paths[i]), 0)
        kp_curr, des_curr = orb.detectAndCompute(curr_img, None)
        
        # Skip if feature extraction failed
        if des_prev is None or des_curr is None:
            continue

        matches = bf.match(des_prev, des_curr)
        
        # Need a minimum of 5 points to calculate Essential Matrix
        if len(matches) < 5: 
            kp_prev, des_prev = kp_curr, des_curr
            continue

        # Extract coordinates
        pts1 = np.float32([kp_prev[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp_curr[m.trainIdx].pt for m in matches])

        # Calculate Essential Matrix and Recover Pose
        E, mask = cv2.findEssentialMat(pts2, pts1, focal=focal, pp=pp, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        
        if E is not None:
            _, R, t, mask = cv2.recoverPose(E, pts2, pts1, focal=focal, pp=pp)
            
            # Update absolute pose (accumulating translation and rotation)
            cur_t = cur_t + cur_R.dot(t) 
            cur_R = R.dot(cur_R)
        
        # Format as 1x12 array and write to text file
        pose_flat = np.hstack((cur_R, cur_t)).flatten()
        f.write(" ".join([str(x) for x in pose_flat]) + "\n")
        
        # Shift current frame to previous frame for the next loop iteration
        kp_prev, des_prev = kp_curr, des_curr
        
        # Progress indicator
        if i % 100 == 0:
            print(f"Processed {i} / {len(img_paths)} frames")
            
print(f"Success! Trajectory saved to {POSE_OUT}")