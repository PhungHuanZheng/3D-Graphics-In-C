#ifndef SCENE_H
#define SCENE_H

#include "common.h"

#include "DataStructures/Matrix.h"
#include "DataStructures/Scene/Camera.h"
#include "DataStructures/Scene/Model.h"

#define DEFAULT_BUFFER 4

typedef struct PointLight {
    Matrix *pos;
} PointLight;

typedef struct Scene {
    // Singleton stuff
    GLFWwindow *window;
    Camera     camera;

    // Multiple per scene
    char       **model_names;
    Model      **models;
    uint32_t   model_count;
    uint32_t   model_capacity;

    char       **light_names;
    PointLight **lights;
    uint32_t   light_count;
    uint32_t   light_capacity;
} Scene;

typedef struct UpdateResult {
    float *frame_buffer;
    float *colour_buffer;
} UpdateResult;

Scene Scene_Create(const int width, const int height, const char *title);

Model* Scene_GetModel     (Scene const *restrict scene, const char *name);
void Scene_RegisterModel  (Scene *scene, const char *name, Model *restrict model);

UpdateResult Scene_Update(Scene *restrict scene);

#endif // !SCENE_H