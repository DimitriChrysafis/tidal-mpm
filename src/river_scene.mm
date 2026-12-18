#include "river_scene.h"
#include <algorithm>
#include <cmath>

void resetPlanks(RiverScene& scene) {
    constexpr float layout[PLANK_COUNT][3] = {
        {34, -58, 0}, {66, -58, 1}, {162, 6, 1}, {194, 6, 0},
        {110, 14, 2}, {48, 70, 2}, {118, 82, 0}, {178, 94, 1}
    };
    for (int i = 0; i < PLANK_COUNT; ++i) {
        scene.boxes[i] = {{layout[i][0], 14.5f, layout[i][1], 0.32f},
                          {15.68f, 14.18f, 4.18f, layout[i][2]}};
    }
    scene.selected = scene.hovered = -1;
    scene.snapped = 0;
    scene.velocity = {};
}

void setRiverSlope(RiverScene& scene, float degrees) {
    scene.slope = std::clamp(degrees, 0.0f, 50.0f);
    float angle = scene.slope * (float(M_PI) / 180.0f);
    scene.cosine = std::cos(angle);
    scene.sine = std::sin(angle);
    float top = FLUME_Y + 138 * scene.sine;
    float z = scene.top_z = FLUME_Z - 138 * scene.cosine;
    float lip = scene.lip_y = std::min(top + 76, 228.0f);
    float low = top - 6.4f;
    scene.boxes[11] = {{FLUME_X, (low + lip) * 0.5f, z - 12, 0.5f},
                       {98.4f, (lip - low) * 0.5f - 0.5f, 13, 0}};
    scene.boxes[12] = {{FLUME_X, lip + 3.6f, z - 21, 0.4f}, {98.4f, 3.6f, 4.5f, 0}};
    for (int i = 0; i < 2; ++i) {
        float x = FLUME_X + (i ? 97.4f : -97.4f);
        scene.boxes[13 + i] = {{x, lip + 3.5f, z - 11.8f, 0.25f}, {1.2f, 3.5f, 13.4f, 1}};
    }
}

RiverScene makeRiver(float slope) {
    RiverScene scene = {};
    resetPlanks(scene);
    scene.boxes[8] = {{FLUME_X, -3.2f, 0, 0.4f}, {97, 3.2f, 138, 0}};
    for (int i = 0; i < 2; ++i) {
        float x = FLUME_X + (i ? 97.4f : -97.4f);
        scene.boxes[9 + i] = {{x, 0.45f, 0, 0.25f}, {1.2f, 1.15f, 138.4f, 1}};
    }
    setRiverSlope(scene, slope);
    return scene;
}
