#include "DataStructures/Scene/Scene.h"


Scene Scene_Create(const int width, const int height, const char *title)
{
    // Init scene and populate
    Scene scene = {0};

    // Init window
    scene.window = glfwCreateWindow(width, height, title, NULL, NULL);
    if (scene.window == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to initialize Scene.\n", __FILE__, __LINE__, __func__);
        glfwTerminate();
        exit(EXIT_FAILURE);
    }
    glfwMakeContextCurrent(scene.window);
    glfwSwapInterval(1);

    // Init single camera for scene
    scene.camera = Camera_Create(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, PI * 0.5f);

    // Setup buffers for models and lights (DEFAULT_BUFFER)
    scene.models = malloc(DEFAULT_BUFFER * sizeof(Model*));
    scene.lights = malloc(DEFAULT_BUFFER * sizeof(PointLight*));
    scene.model_names = malloc(DEFAULT_BUFFER * sizeof(char*));
    scene.light_names = malloc(DEFAULT_BUFFER * sizeof(char*));
    scene.model_count = 0;
    scene.light_count = 0;

    return scene;
}

Model* Scene_GetModel(Scene const *restrict scene, const char *name)
{
    // Guards
    if (scene == NULL || name == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Parameters cannot be null.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    uint32_t model_index = 0;
    for (uint32_t N = scene->model_count; model_index < N; model_index++)
    {
        if (strcmp(name, scene->model_names[model_index]) == 0)
            return scene->models[model_index];
    }
    return NULL;
}

void Scene_RegisterModel(Scene *scene, const char *name, Model *restrict model)
{
    // Guards
    if (scene == NULL || name == NULL || model == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Parameters cannot be null.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    // Prepare space for +1 model
    if (scene->model_count >= scene->model_capacity)
    {
        char **temp_names = realloc(scene->model_names, scene->model_capacity * 2 * sizeof(char*));
        Model **temp_models = realloc(scene->models, scene->model_capacity * 2 * sizeof(Model*));
        if (temp_names == NULL || temp_models == NULL)
        {
            free(temp_names);
            free(temp_models);
            fprintf(stderr, "[ERROR] %s:%d (%s): Failed to increase Model buffer size.\n", __FILE__, __LINE__, __func__);
            exit(EXIT_FAILURE);
        }
        scene->model_names = temp_names;
        scene->models = temp_models;
        scene->model_capacity *= 2;
    }

    // Register model
    scene->model_names[scene->model_count] = malloc(strlen(name) + 1);
    if (scene->model_names[scene->model_count] == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to register model name.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }
    strcpy(scene->model_names[scene->model_count], name);
    scene->models[scene->model_count] = model;
    scene->model_count++;
}