#include "DataStructures/Scene/Camera.h"

#include <stdbool.h>

#include "common.h"

static void _calculate_dir_vectors(Camera *camera, Matrix **forward, Matrix **right, Matrix **up)
{
    // Calculate vectors
    Matrix *_forward = MVector_Normalize(MVector_Create3D(cosf(camera->yaw) * cosf(camera->pitch),
                                                            sinf(camera->pitch),
                                                            sinf(camera->yaw) * cosf(camera->pitch)));
    Matrix *_right = MVector_Normalize(MVector_Cross3D(_forward, MVector_Create3D(0.0f, 1.0f, 0.0f), false));
    Matrix *_up    = MVector_Normalize(MVector_Cross3D(_right, _forward, false));

    // Copy data over
    memcpy((*forward)->data, _forward->data, 3 * sizeof(float));
    memcpy((*right)->data, _right->data, 3 * sizeof(float));
    memcpy((*up)->data, _up->data, 3 * sizeof(float));
}

Camera Camera_Create(const float x, const float y, const float z, const float roll, const float pitch, const float yaw)
{
    Camera camera = {
        .pos = MVector_Create4D(x, y, z, 1.0f),
        .vel = MVector_Create4D(0.0f, 0.0f, 0.0f, 0.0f),
        .fov_scale = 2.0f,
        .roll = roll,
        .pitch = pitch,
        .yaw = yaw,
        .forward = MVector_Create4D(1.0f, 1.0f, 1.0f, 0.0f),
        .right = MVector_Create4D(1.0f, 10.0f, 1.0f, 0.0f),
        .up = MVector_Create4D(1.0f, 1.0f, 1.0f, 0.0f),
        .movement_speed_scale = MOVEMENT_SPEED,
        .rotation_speed_scale = ROTATION_SPEED
    };
    _calculate_dir_vectors(&camera, &camera.forward, &camera.right, &camera.up);

    return camera;
}

void Camera_HandleMovement(Camera *camera, GLFWwindow* window, const float dt)
{
    MatrixPool *move_pool = OPEN_MATRIX_POOL();

    // Only recalculate if keys are pressed
    bool wasd_pressed = false, lrud_pressed = false;

    // WASD movement based on camera forward
    Matrix *vel = MVector_Create4D(0.0f, 0.0f, 0.0f, 0.0f);
    if (glfwGetKey(window, GLFW_KEY_W)          == GLFW_PRESS) { Matrix_AddInPlace(vel, camera->forward); wasd_pressed = true; }
    if (glfwGetKey(window, GLFW_KEY_A)          == GLFW_PRESS) { Matrix_SubInPlace(vel, camera->right);   wasd_pressed = true; }
    if (glfwGetKey(window, GLFW_KEY_S)          == GLFW_PRESS) { Matrix_SubInPlace(vel, camera->forward); wasd_pressed = true; }
    if (glfwGetKey(window, GLFW_KEY_D)          == GLFW_PRESS) { Matrix_AddInPlace(vel, camera->right);   wasd_pressed = true; }
    if (glfwGetKey(window, GLFW_KEY_SPACE)      == GLFW_PRESS) { Matrix_AddInPlace(vel, MVector_Create4D( 0.0f,  1.0f, 0.0f, 0.0f)); wasd_pressed = true; }
    if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) { Matrix_AddInPlace(vel, MVector_Create4D( 0.0f, -1.0f, 0.0f, 0.0f)); wasd_pressed = true; }

    if (wasd_pressed)
    {
        memcpy(camera->vel->data, vel->data, 4 * sizeof(float));
        camera->vel->flags = vel->flags;

        // Normalize if not zero vector
        if (!(vel->data[0] == 0.0f && vel->data[1] == 0.0f && vel->data[2] == 0.0f))
            MVector_NormalizeInPlace(camera->vel);

        // Update velocity
        Matrix const *step = Matrix_Scale(camera->vel, camera->movement_speed_scale * dt);
        Matrix_AddInPlace(camera->pos, step);
    }

    // Rotation
    float rotation = camera->rotation_speed_scale * dt;
    if (glfwGetKey(window, GLFW_KEY_UP)    == GLFW_PRESS) { camera->pitch += rotation; lrud_pressed = true; }
    if (glfwGetKey(window, GLFW_KEY_DOWN)  == GLFW_PRESS) { camera->pitch -= rotation; lrud_pressed = true; }
    if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) { camera->yaw   += rotation; lrud_pressed = true; }
    if (glfwGetKey(window, GLFW_KEY_LEFT)  == GLFW_PRESS) { camera->yaw   -= rotation; lrud_pressed = true; }

    if (lrud_pressed)
    {
        // Recalculate forward, up, right vectors of camera
        camera->pitch = (camera->pitch > MAX_PITCH) ? MAX_PITCH : (camera->pitch < -MAX_PITCH) ? -MAX_PITCH : camera->pitch;
        _calculate_dir_vectors(camera, &camera->forward, &camera->right, &camera->up);
    }
    
    DESTROY_MATRIX_POOL(move_pool);
}