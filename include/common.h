#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#define GLEW_NO_GLU
#include <GL/glew.h>
#include <GLFW/glfw3.h>

#ifndef PI
#define PI 3.14159265358979323846
#endif

#ifndef nodiscard
#define nodiscard __attribute__((warn_unused_result)) 
#endif

#endif // !COMMON_H