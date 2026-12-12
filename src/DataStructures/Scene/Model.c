#include "DataStructures/Scene/Model.h"

#include "common.h"
#include "DataStructures/Matrix.h"
#include "DataStructures/Scene/Camera.h"


Model Model_LoadModelFromOBJ(char const *filepath)
{
    // Open file as text file
    FILE *file = fopen(filepath, "r");
    if (file == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Unable to open file at %s.\n", __FILE__, __LINE__, __func__, filepath);
        exit(EXIT_FAILURE);
    }

    char line[256];
    size_t vertex_count = 0;
    size_t face_count = 0;

    // First pass to count number of each
    while (fgets(line, sizeof(line), file)) 
    {
        if      (strncmp(line, "v ", 2) == 0) vertex_count ++;
        else if (strncmp(line, "f ", 2) == 0) face_count ++;
    }
    rewind(file);

    // Allocate for returned model
    Face *temp_faces = malloc(face_count * sizeof(Face));
    if (temp_faces == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for Model at %s.\n", __FILE__, __LINE__, __func__, filepath);
        exit(EXIT_FAILURE);
    }
    Matrix **temp_vertices = malloc(vertex_count * sizeof(Matrix*));
    if (temp_vertices == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for Model at %s.\n", __FILE__, __LINE__, __func__, filepath);
        exit(EXIT_FAILURE);
    }
    Model model = {.vertices = temp_vertices, .vertex_count = vertex_count, .faces = temp_faces, .face_count = face_count};

    // Indexing stuff
    size_t vertex_buffer_index = 0;
    size_t face_buffer_index = 0;
    uint32_t i1, i2, i3;

    // Populate buffers
    while (fgets(line, sizeof(line), file)) 
    {
        // Fill vertex buffer with unique points
        if (strncmp(line, "v ", 2) == 0) 
        {   
            Matrix* v = MVector_Create4D(0.0f, 0.0f, 0.0f, 1.0f);
            sscanf(line + 2, "%f %f %f", &v->data[0], &v->data[1], &v->data[2]);
            model.vertices[vertex_buffer_index++] = v;
        }

        // Assumes 1D vertex array is populated, populates faces
        else if (strncmp(line, "f ", 2) == 0) 
        {
            sscanf(line + 2, "%u/%*u/%*u %u/%*u/%*u %u/%*u/%*u", &i1, &i2, &i3);
            Face face = {.vertIDs = {i1 - 1, i2 - 1, i3 - 1}};
            model.faces[face_buffer_index++] = face;
        }
    }

    fclose(file);
    return model;
}

float* Model_ToFloatBuffer(Model *model)
{
    // Allocate float buffer to return (faces * vertices per face * floats per vertex)
    float *buffer = malloc(model->face_count * 3 * 3 * sizeof(float));
    if (buffer == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for float buffer.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    // Iterate over faces
    for (int i = 0, k = 0, n = model->face_count; i < n; i++)
    {   
        // Iterate over vertices (3) of faces, populate with floats
        for (int j = 0; j < 3; j++, k+=3)
        {
            Matrix const *v = model->vertices[model->faces[i].vertIDs[j]];
            buffer[k    ] = Matrix_Get(v, 0, 0);
            buffer[k + 1] = Matrix_Get(v, 1, 0);
            buffer[k + 2] = Matrix_Get(v, 2, 0);
        }
    }

    return buffer;
}

Model Model_DeepCopy(Model const *restrict model)
{
    // Prepare copy of model struct
    Model model_cpy = {
        .vertices = malloc(model->vertex_count * sizeof(Matrix*)), 
        .vertex_count = model->vertex_count, 
        .faces    = malloc(model->face_count * sizeof(Face)),
        .face_count = model->face_count
    };
    if (model_cpy.vertices == NULL || model_cpy.faces == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for Model copy.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    // Deep copy vertices (matrices) and indexes (faces)
    for (uint32_t i = 0; i < model->vertex_count; i++)
        model_cpy.vertices[i] = Matrix_DeepCopy(model->vertices[i]);
    memcpy(model_cpy.faces, model->faces, model->face_count * sizeof(Face));

    return model_cpy;
}

void Model_ApplyTransformations4x4(Model *restrict model, Matrix const *restrict transforms[], const uint32_t N)
{
    // N == 0 guard
    if (N == 0) 
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): N must be greater than 0.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    // Open transform pool to hold transformation and dot product results etc etc
    MatrixPool* transform_pool = OPEN_MATRIX_POOL();

    // Init master matrix
    Matrix const *masterT = transforms[0];

    // Expect T1 -> T2 -> T3 -> T4
    // Pre-generate master transformation matrix T4 • (T3 • (T2 • T1))
    for (uint32_t i = 0; i < N; i++) 
    {
        // Check that all are 4x4 matrices
        if (transforms[i]->rows != 4 || transforms[i]->cols != 4)
        {
            fprintf(stderr, "[ERROR] %s:%d (%s): Expected an array of 4x4 matrices, got a Matrix of shape (%u, %u) at index %u.\n", __FILE__, __LINE__, __func__, transforms[i]->rows, transforms[i]->cols, i);
            exit(EXIT_FAILURE);
        }
        if (i == 0) continue;

        masterT = Matrix_Dot(transforms[i], masterT);
    }

    // Apply transformations to copy of model
    for (uint32_t i = 0; i < model->vertex_count; i++)
    {
        memcpy(model->vertices[i]->data, Matrix_Dot(masterT, model->vertices[i])->data, 4 * sizeof(float));
    }

    // Auto clean up memory
    DESTROY_MATRIX_POOL(transform_pool);
}

static int _compare_faces(const void *a, const void *b)
{
    const Face *pa = (const Face *)a;
    const Face *pb = (const Face *)b;
    return (pa->z_sum > pb->z_sum) - (pa->z_sum < pb->z_sum);
}

void Model_ProjectToCamera(Model *restrict model, Camera const *restrict camera)
{
    MatrixPool *proj_pool = OPEN_MATRIX_POOL();

    // Cache model vertices for access
    Matrix **model_vertices = model->vertices;
    uint32_t writeIndex = 0;

    // Backface culling
    for (uint32_t i = 0, N = model->face_count; i < N; i++)
    {
        // Grab vertices and unpad to Vector3
        uint32_t const *face_vertices = model->faces[i].vertIDs;
        Matrix const *V0 = MVector_UnpadHomogeneous4D(model_vertices[face_vertices[0]]);
        Matrix const *V1 = MVector_UnpadHomogeneous4D(model_vertices[face_vertices[1]]);
        Matrix const *V2 = MVector_UnpadHomogeneous4D(model_vertices[face_vertices[2]]);

        // Get normal of face
        Matrix const *V0_V1 = Matrix_Sub(V1, V0);
        Matrix const *V0_V2 = Matrix_Sub(V2, V0);
        Matrix const *faceN = MVector_Cross3D(V0_V1, V0_V2, false);

        // Check dotprod faceN • cameraToFace, remove from model if backface (dotprod > 0)
        Matrix const *cameraPos = MVector_UnpadHomogeneous4D(camera->pos);
        Matrix const *cameraToFace = Matrix_Sub(V0, cameraPos);
        const float dotprod = MVector_Dot(cameraToFace, faceN);

        Face *model_faces = model->faces;

        // If face visible to camera, keep face else cull
        if (dotprod <= 0.0f)
        {
            model->faces[writeIndex] = model->faces[i];

            // Cache for looping
            uint32_t *face_vert_ids = model_faces[i].vertIDs;

            // Calculate z_sum for visible faces
            float z_sum = 0.0f;
            for (uint32_t j = 0; j < 3; j++)
            {
                // Get scalar depth from camera
                Matrix const *v = model_vertices[face_vert_ids[j]];
                float v_depth = MVector_Dot(Matrix_Sub(v, camera->pos), camera->forward);
                z_sum += v_depth;
            }
            model->faces[writeIndex].z_sum = z_sum;

            writeIndex++;
        }
        DRAIN_MATRIX_POOL(proj_pool);
    }
    model->face_count = writeIndex;

    // Sort faces (z buffer) for painters algorithm
    qsort(model->faces, model->face_count, sizeof(Face), _compare_faces);

    // Iterate over vertices of model to project each point
    for (uint32_t i = 0, N = model->vertex_count; i < N; i++)
    {
        // Grab vertex and offset from camera
        Matrix *v = model->vertices[i];
        Matrix *delta = Matrix_Sub(v, camera->pos);

        // Skip if z == 0, grab depth 
        float z = MVector_Dot(delta, camera->forward);
        if (z <= 1e-6) continue;
        float inv_z = 1 / z;

        // Project to camera's plane
        Matrix_Set(v, 0, 0, MVector_Dot(delta, camera->right) * inv_z * camera->fov_scale);
        Matrix_Set(v, 1, 0, MVector_Dot(delta, camera->up) * inv_z * camera->fov_scale);
        Matrix_Set(v, 2, 0, 0.0f); 
    }
    
    DESTROY_MATRIX_POOL(proj_pool);
}