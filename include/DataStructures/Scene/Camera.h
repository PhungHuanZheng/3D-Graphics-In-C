#ifndef CAMERA_H
#define CAMERA_H

#include "common.h"
#include "DataStructures/Matrix.h"

#define MOVEMENT_SPEED 2.0f
#define ROTATION_SPEED 1.0f
#define MAX_PITCH 1.5533f

typedef struct Camera {
    Matrix *pos;
    Matrix *vel;

    float fov_scale;

    float roll;
    float pitch;
    float yaw;

    Matrix *forward;
    Matrix *right;
    Matrix *up;

    float movement_speed_scale;
    float rotation_speed_scale;
} Camera;

Camera Camera_Create(const float x, const float y, const float z, const float roll, const float pitch, const float yaw);

void Camera_HandleMovement(Camera *camera, GLFWwindow* window, const float dt);

#endif // !CAMERA_H