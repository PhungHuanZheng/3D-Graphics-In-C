#ifndef MODEL_H
#define MODEL_H

#include "common.h"
#include "DataStructures/Matrix.h"
#include "DataStructures/Scene/Camera.h"

typedef struct Face {
    uint32_t vertIDs[3];
    float    z_sum;

    float r, g, b;
} Face;

typedef struct Model {
    // Flat array of vertices
    Matrix   **vertices;
    uint32_t vertex_count;

    // Faces hold pointers to vertices (matrices)
    Face     *faces;
    uint32_t face_count;
} Model;

nodiscard Model  Model_LoadModelFromOBJ(char const *filepath);
nodiscard Model  Model_DeepCopy(Model const *restrict model);
nodiscard float* Model_ToFloatBuffer(Model *model);

void             Model_ProjectToCamera(Model *restrict model, Camera const *restrict camera);
void             Model_ApplyTransformations4x4(Model *restrict model, Matrix const *restrict transforms[], const uint32_t N);

#endif // !MODEL_H
