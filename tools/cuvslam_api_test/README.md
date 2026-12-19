# cuvslam.so tests

```
Download cuvslam_api_test datasets from

\\netapp-ru02\cuvslam\sequences\cuvslam_api_test

cuvslam_api_test will load dataset from current directory
so setup working directory before start, or set CUVSLAM_API_TEST_DATA_FOLDER. CUVSLAM_API_TEST_ODOM_POSES_FILE and
CUVSLAM_API_TEST_SLAM_POSES_FILE name the files to write the poses to.

How to run:
cd [cuvslam_api_test datasets directory]/MH_01_easy
~/cuvslam/build/bin/cuvslam_api_test

Update CUVSLAM_LIBRARIES in CMakeLists.txt to check .so from external build
```
