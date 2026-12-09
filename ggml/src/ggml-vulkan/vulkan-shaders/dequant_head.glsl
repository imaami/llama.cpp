#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require

layout (push_constant) uniform parameter
{
    uint M;
    uint K;
    uint stride_a;
    uint stride_b;
    uint nel;
} p;

uint dequant_group_x() {
#ifdef DEQUANT_TRANSPOSE
    return gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
#else
    return gl_WorkGroupID.x;
#endif
}

#include "types.glsl"
