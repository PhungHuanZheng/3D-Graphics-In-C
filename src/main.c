#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common.h"
#include "DataStructures/Matrix.h"
#include "DataStructures/Scene/Model.h"
#include "DataStructures/Scene/Camera.h"

int main(void)
{
#pragma region Setup

    MatrixPool *setup_pool = OPEN_MATRIX_POOL(); 
    Model utah_teapot      = Model_LoadModelFromOBJ("assets/utah_teapot_16.obj");
    Camera camera = Camera_Create(0.0f, 0.0f, 0.0f, 
                                  0.0f, 0.0f, PI * 0.5f);
    float deltaTime = 0.0f; // Time between current frame and last frame
    float lastFrame = 0.0f; // Time of last frame

    for (size_t f = 0; f < utah_teapot.face_count; f++)
    {
        utah_teapot.faces[f].r = (float)rand() / (float)RAND_MAX;
        utah_teapot.faces[f].g = (float)rand() / (float)RAND_MAX;
        utah_teapot.faces[f].b = (float)rand() / (float)RAND_MAX;
    }

    MatrixPool *frame_pool = OPEN_MATRIX_POOL();

    float angle = 0.0f;

    if (!glfwInit()) return -1;

    GLFWwindow *window = glfwCreateWindow(800, 800, "Haiiiii", NULL, NULL);
    if (!window) {
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    // Initialize GLEW before calling any gl* functions
    if (glewInit() != GLEW_OK) {
        fprintf(stderr, "Failed to initialize GLEW\n");
        glfwTerminate();
        return -1;
    }

    GLuint VertexArrayID;
    glGenVertexArrays(1, &VertexArrayID);
    glBindVertexArray(VertexArrayID);

    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glEnable(GL_DEPTH_TEST);
    glLineWidth(0.5f);

    // This will identify our vertex buffer
    GLuint vertexbuffer;
    // Generate 1 buffer, put the resulting identifier in vertexbuffer
    glGenBuffers(1, &vertexbuffer);
    // The following commands will talk about our 'vertexbuffer' buffer
    glBindBuffer(GL_ARRAY_BUFFER, vertexbuffer);
    // Give our vertices to OpenGL.
    glBufferData(GL_ARRAY_BUFFER, utah_teapot.face_count * 3 * 3 * sizeof(float), NULL, GL_DYNAMIC_DRAW);

    size_t total_floats = utah_teapot.face_count * 3 * 3;
    float *color_buffer = malloc(total_floats * sizeof(float));

    GLuint colorbuffer;
    glGenBuffers(1, &colorbuffer);
    glBindBuffer(GL_ARRAY_BUFFER, colorbuffer);
    glBufferData(GL_ARRAY_BUFFER, utah_teapot.face_count * 3 * 3 * sizeof(float), NULL, GL_DYNAMIC_DRAW);
    
#pragma endregion

#pragma region Draw

    while (!glfwWindowShouldClose(window)) 
    {
        // Delta time
        float currentFrame = (float)glfwGetTime();
        deltaTime = currentFrame - lastFrame;
        lastFrame = currentFrame;
        if (deltaTime > 0.1f) deltaTime = 0.1f;

        glClearColor(0.1f, 0.2f, 0.3f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        // Transformation Matrices :3
        Matrix *center = Matrix_CreateTranslate3D(0.0f, -1.575f, 0.0f);
        Matrix *rot1 = Matrix_CreateRotate3D(angle, Y_AXIS, true);
        Matrix *rot2 = Matrix_CreateRotate3D(angle, X_AXIS, true);
        Matrix *rot3 = Matrix_CreateRotate3D(angle, Z_AXIS, true);
        Matrix *tran = Matrix_CreateTranslate3D(0, 0, 5.0f);
        angle += 0.0025f;

        // Apply transformations and generate float buffer every frame
        Model frame_model = Model_DeepCopy(&utah_teapot);
        Model_ApplyTransformations4x4(&frame_model, (Matrix const *[]){center, rot1, rot2, rot3, tran}, 5);
        Model_ProjectToCamera(&frame_model, &camera);
        float *frame_buffer = Model_ToFloatBuffer(&frame_model);

        // Generate colour buffer for every corresponding face
        size_t visible_floats = frame_model.face_count * 3 * 3;
        float *frame_colors = malloc(visible_floats * sizeof(float));

        for (size_t f = 0; f < frame_model.face_count; f++)
        {
            for (int v = 0; v < 3; v++)
            {
                size_t idx = (f * 3 + v) * 3;
                frame_colors[idx + 0] = frame_model.faces[f].r;
                frame_colors[idx + 1] = frame_model.faces[f].g;
                frame_colors[idx + 2] = frame_model.faces[f].b;
            }
        }

        // 2. Upload & draw
        glBindBuffer(GL_ARRAY_BUFFER, colorbuffer);
        glBufferSubData(GL_ARRAY_BUFFER, 0, visible_floats * sizeof(float), frame_colors);
        glEnableClientState(GL_COLOR_ARRAY);
        glColorPointer(3, GL_FLOAT, 0, (void*)0);

        glBindBuffer(GL_ARRAY_BUFFER, vertexbuffer);
        glBufferSubData(GL_ARRAY_BUFFER, 0, frame_model.face_count * 3 * 3 * sizeof(float), frame_buffer);
        glEnableClientState(GL_VERTEX_ARRAY);
        glVertexPointer(3, GL_FLOAT, 0, (void*)0);

        glDrawArrays(GL_TRIANGLES, 0, frame_model.face_count * 3);

        glDisableClientState(GL_VERTEX_ARRAY);
        glDisableClientState(GL_COLOR_ARRAY);

        glfwSwapBuffers(window);
        glfwPollEvents();

        free(frame_buffer);
        free(frame_model.faces);
        free(frame_model.vertices);

        DRAIN_MATRIX_POOL(frame_pool);

        Camera_HandleMovement(&camera, window, deltaTime);

        free(frame_colors);
    }

#pragma endregion

#pragma region Exit

    DESTROY_MATRIX_POOL(setup_pool);
    DESTROY_MATRIX_POOL(frame_pool);
    glDeleteBuffers(1, &vertexbuffer);
    glDeleteVertexArrays(1, &VertexArrayID);
    glDeleteBuffers(1, &colorbuffer);
    free(color_buffer);
    
    free(utah_teapot.faces);
    free(utah_teapot.vertices);

    glfwTerminate();
    return 0;

#pragma endregion
}
