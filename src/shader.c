/*
 * shader.c — SPIR-V stereo injection, deferred to pipeline creation
 *
 * Path A — pipeline has existing TCS+TES: patch TES with gl_ViewIndex.
 *
 * Path B — VS-based pipeline (no existing tessellation): patch VS directly
 *           with gl_ViewIndex. Works on any driver that properly implements
 *           VK_KHR_multiview (all current NVIDIA, AMD, Intel drivers).
 *           This replaces the TCS+TES injection approach which was a
 *           426.06-specific workaround and causes interface mismatch crashes
 *           on newer drivers due to strict PerVertex block validation.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#include "stereo_icd.h"
#include "tes_inject.h"
#include "spirv/unified1/spirv.h"

#define SpvExecVertex           0
#define SpvExecTessEval         2
#define SpvExecGeometry         3
#define SpvExecFragment         4
#define SpvExecMeshEXT          5365
#define SpvStorageOutput        3
#define SpvStorageInput         1
#define SPIRV_MAGIC             0x07230203u

/* ── Dynamic SPIR-V word buffer ─────────────────────────────────────────── */
typedef struct {
    uint32_t *w;
    size_t n;
    size_t cap;
} SpvBuf;
static bool
sb_init(
    SpvBuf *b,
    size_t c)
{
    b->w = malloc(c * sizeof(uint32_t));
    b->n = 0;
    b->cap = c;
    return b->w != NULL;
}
static void
sb_free(
    SpvBuf *b)
{
    free(b->w);
    b->w = NULL;
    b->n = 0;
    b->cap = 0;
}
static bool
sb_push(
    SpvBuf *b,
    uint32_t v)
{
    if (b->n >= b->cap)
    {
        size_t new_cap = b->cap ? b->cap * 2 : 64;
        uint32_t *p = realloc(
            b->w,
            new_cap * sizeof(uint32_t));
        if (!p)
            return false;
        b->w = p;
        b->cap = new_cap;
    }
    b->w[b->n++] = v;
    return true;
}
static bool
sb_push_n(
    SpvBuf *b,
    const uint32_t *v,
    size_t c)
{
    for (size_t i = 0; i < c; i++)
    {
        if (!sb_push(b, v[i]))
            return false;
    }
    return true;
}
static inline uint32_t
op_(
    uint32_t op,
    uint32_t wc)
{
    return (wc << 16) | op;
}

/* ── Matrix provenance helpers ───────────────────────────────────────────── */

typedef struct
{
    const uint32_t *words;
    size_t          count;
    uint32_t bound;
    bool is_patchable;
    bool has_mv_cap;
    /* Diagnostics */
    bool has_emit_vertex;
    bool has_viewindex_builtin;
    /* Execution model */
    int exec_model;
    /* Builtins */
    uint32_t pos_var;
    uint32_t pos_member_idx;
    uint32_t pos_ptr_type;
    bool     pos_is_block;
    uint32_t pos_block_type[8];
    uint32_t pos_block_count;
    uint32_t view_var;
    /* Common types */
    uint32_t ft;
    uint32_t v2t;
    uint32_t v4t;
    uint32_t it;
    uint32_t ut;
    uint32_t bt_type;
    uint32_t bt;
    uint32_t ptr_in_v2;
    uint32_t ptr_out_v4;
    uint32_t ptr_in_int;
    /* Entry point */
    uint32_t entry_function;
    size_t entry_function_word;
    size_t fn_word;
    /* Function writing Position */
    uint32_t position_function;
    /* Geometry */
    uint32_t emit_count;
    uint32_t geometry_input_locations[32];
    uint32_t geometry_input_vars[32];
    uint32_t geometry_input_var_count;
    uint32_t geometry_input_mode;
    uint32_t geometry_output_mode;
    uint32_t geometry_output_vertices;
    uint32_t geometry_location_count;
    uint32_t geometry_uniform_count;
    uint32_t geometry_uniform_array_lengths[8];
    bool geometry_has_image;
    bool geometry_has_sampler;
    /* Mesh output Position */
    uint32_t mesh_vertices_var;
    uint32_t mesh_vertices_type;
    uint32_t mesh_vertices_ptr_type;
    uint32_t mesh_per_vertex_type;
    uint32_t mesh_position_member;
    bool mesh_position_found;
    uint32_t mesh_vertices_array_type;
    /* Shader analysis */
    uint32_t dot_count;
    bool has_matrix_ops;
    bool has_vector_matrix_ops;
    bool has_direct_position_write;
    bool has_v2_position_input;
    /* VS reads a Uniform/StorageBuffer/PushConstant variable (matrices, often via dp4 helper
     * functions that leave no OpMatrixTimes/OpDot) and has user vertex attributes. */
    bool has_buffer_var;
    bool has_vertex_attr;
    uint32_t loc_ids[64];
    uint32_t loc_id_count;
    /* Matrix provenance tracking */
    uint32_t location0_vars[16];
    uint32_t location0_count;
    uint32_t screen_values[16];
    uint32_t screen_value_count;
    bool screen_has_zw_use;
    uint32_t value_capacity;
    uint8_t *value_from_matrix;
    uint8_t *is_matrix_type;
    uint8_t *is_matrix_ptr;
    /* Projection UBO discovery */
    uint32_t proj_struct_type;
    uint32_t proj_ptr_type;
    uint32_t proj_var;
    uint32_t proj_set;
    uint32_t proj_binding;
    uint32_t proj_member_mask;
    VkBool32 proj_found;
    /* projection load tracking */
    uint32_t proj_access_count;
    uint32_t proj_load_count;
    uint32_t proj_mtv_count;
    /* Projection provenance per SSA value */
    uint8_t *is_proj_value;
    uint8_t *is_view_value;
    /* ---------- NEW ---------- */
    /* Value was reconstructed from depth/screen-space rather than world-space. */
    uint8_t *is_screen_value;
    /* Number of reconstruction operations detected. */
    uint32_t screen_reconstruct_count;
} SpvMod;

static inline bool valid_id(const SpvMod *m, uint32_t id)
{
    return id < m->value_capacity;
}

static inline uint8_t matrix_value(const SpvMod *m, uint32_t id)
{
    return valid_id(m, id) ? m->value_from_matrix[id] : 0;
}

static inline void set_matrix_value(SpvMod *m, uint32_t id, uint8_t value)
{
    if (valid_id(m, id))
        m->value_from_matrix[id] = value;
}

static inline uint8_t matrix_ptr(const SpvMod *m, uint32_t id)
{
    return valid_id(m, id) ? m->is_matrix_ptr[id] : 0;
}

static inline void set_matrix_ptr(SpvMod *m, uint32_t id, uint8_t value)
{
    if (valid_id(m, id))
        m->is_matrix_ptr[id] = value;
}

static inline uint8_t matrix_type(const SpvMod *m, uint32_t id)
{
    return valid_id(m, id) ? m->is_matrix_type[id] : 0;
}

static inline void set_matrix_type(SpvMod *m, uint32_t id, uint8_t value)
{
    if (valid_id(m, id))
        m->is_matrix_type[id] = value;
}

static inline uint8_t proj_value(const SpvMod *m, uint32_t id)
{
    return valid_id(m, id) ? m->is_proj_value[id] : 0;
}

static inline void set_proj_value(SpvMod *m, uint32_t id, uint8_t value)
{
    if (valid_id(m, id))
        m->is_proj_value[id] = value;
}

static inline uint8_t view_value(const SpvMod *m, uint32_t id)
{
    return (id < m->value_capacity) ? m->is_view_value[id] : 0;
}

static inline void set_view_value(SpvMod *m, uint32_t id, uint8_t v)
{
    if (id < m->value_capacity)
        m->is_view_value[id] = v;
}

static inline uint8_t matrix_or2(const SpvMod *m,
                                 uint32_t a,
                                 uint32_t b)
{
    return matrix_value(m, a) | matrix_value(m, b);
}

static void free_spv_provenance(SpvMod *m)
{
    free(m->value_from_matrix);
    free(m->is_matrix_type);
    free(m->is_matrix_ptr);
    free(m->is_proj_value);
    free(m->is_view_value);
    m->value_from_matrix = NULL;
    m->is_matrix_type    = NULL;
    m->is_matrix_ptr     = NULL;
    m->is_proj_value     = NULL;
    m->is_view_value     = NULL;
    m->value_capacity = 0;
}

static uint64_t hash_spv(const uint32_t *data, size_t words);

static bool
spv_resolve_u32_constant(const SpvMod *m, uint32_t id, uint32_t *value)
{
    if (!m || !value || !m->words)
        return false;
    for (size_t i = 5; i < m->count; )
    {
        uint32_t op = m->words[i] & 0xffffu;
        uint32_t wc = m->words[i] >> 16;
        if (!wc || i + wc > m->count)
            break;
        if (op == SpvOpConstant && wc >= 4 && m->words[i + 2] == id)
        {
            *value = m->words[i + 3];
            return true;
        }
        i += wc;
    }
    return false;
}

static const char *
spv_op_name(uint32_t op);

static bool is_location0_var(const SpvMod *m,uint32_t id)
{
    for(uint32_t n=0;n<m->location0_count;n++)
    {
        if(m->location0_vars[n]==id)
            return true;
    }
    return false;
}
static bool is_screen_value(const SpvMod *m,uint32_t id)
{
    for(uint32_t n=0;n<m->screen_value_count;n++)
    {
        if(m->screen_values[n]==id)
            return true;
    }
    return false;
}

static void do_scan(SpvMod *m, bool p2)
{
    const uint32_t *w=m->words;
    uint32_t current_function = 0;
    if(!p2)
    {
        m->geometry_location_count=0;
        m->geometry_input_var_count=0;
        m->has_buffer_var=false;
        m->has_vertex_attr=false;
        m->loc_id_count=0;
    }
    #define MAT(id)        matrix_value(m, (id))
    #define SETMAT(id,v)   set_matrix_value(m, (id), (v))
    #define PTR(id)        matrix_ptr(m, (id))
    #define SETPTR(id,v)   set_matrix_ptr(m, (id), (v))
    #define TYPE(id)       matrix_type(m, (id))
    #define SETTYPE(id,v)  set_matrix_type(m, (id), (v))
    #define PROJ(id)       proj_value(m, (id))
    #define SETPROJ(id,v)  set_proj_value(m, (id), (v))
    #define VIEW(id)       view_value(m, (id))
    #define SETVIEW(id,v)  set_view_value(m, (id), (v))
    for (size_t i=5;i<m->count;) {
        uint32_t op=w[i]&0xffff, wc=w[i]>>16;
        if (!wc||i+wc>m->count) break;
        if (!p2)
        {
        switch(op) {
            case SpvOpDot:
                m->dot_count++;
                break;
            case SpvOpAccessChain:
            case SpvOpInBoundsAccessChain:
            case SpvOpPtrAccessChain:
                if (wc >= 4 &&
                    w[i + 2] < m->value_capacity &&
                    w[i + 3] < m->value_capacity)
                {
                    SETPTR(w[i + 2], PTR(w[i + 3]));
                }
                if (wc >= 5 &&
                    w[i+3] == m->proj_var)
                {
                    uint32_t member_id = w[i + 4];
                    uint32_t member_value = member_id;
                    (void)spv_resolve_u32_constant(
                        m,
                        member_id,
                        &member_value);
                    m->proj_access_count++;
                    m->proj_found = VK_TRUE;
                    /* Only tag matrix members */
                    switch (member_value)
                    {
                        case 0: /* view */
                        case 1: /* viewI */
                        case 2: /* projection */
                        case 3: /* projectionI */
                        case 4: /* viewProj */
                        case 5: /* prevViewProj */
                            SETPROJ(
                                w[i + 2],
                                member_value + 1);
                            if (member_value == 2)
                                SETVIEW(
                                    w[i + 2],
                                    1);
                            break;
                        default:
                            break;
                    }
                    STEREO_LOG(
                        "PROJ_ACCESS result=%u base=%u index_id=%u member=%u",
                        w[i+2],
                        w[i+3],
                        member_id,
                        member_value);
                    STEREO_LOG(
                        "PROJ_ACCESS result=%u member=%u count=%u",
                        w[i+2],
                        member_value,
                        m->proj_access_count);
                }
                break;
            case SpvOpLoad:
                if (wc >= 4 &&
                    w[i + 2] < m->value_capacity &&
                    w[i + 3] < m->value_capacity)
                {
                    SETMAT(
                        w[i + 2],
                        MAT(w[i + 3]) || PTR(w[i + 3]));
                }
                if(wc>=4&&is_location0_var(m,w[i+3]))
                {
                    if(m->screen_value_count<16)
                        m->screen_values[m->screen_value_count++]=w[i+2];
                    STEREO_LOG("SCREEN_LOAD result=%u input=%u",w[i+2],w[i+3]);
                }
                if (wc >= 4)
                {
                    if (PROJ(w[i + 3]))
                    {
                        SETPROJ(w[i + 2], PROJ(w[i + 3]));
                        m->proj_load_count++;
                        STEREO_LOG(
                            "PROJ_LOAD id=%u src=%u count=%u proj=%u",
                            w[i+2],
                            w[i+3],
                            m->proj_load_count,
                            PROJ(w[i + 2]));
                    }
                    if (VIEW(w[i + 3]))
                    {
                        SETVIEW(w[i + 2], VIEW(w[i + 3]));
                    }
                }
                break;
            case SpvOpCompositeExtract:
                if (wc >= 5 &&
                    w[i + 2] < m->value_capacity &&
                    w[i + 3] < m->value_capacity)
                {
                    SETMAT(w[i + 2], MAT(w[i + 3]));
                    if (PROJ(w[i + 3]))
                    {
                        STEREO_LOG(
                            "PROJ_EXTRACT result=%u src=%u member=%u",
                            w[i + 2],
                            w[i + 3],
                            PROJ(w[i + 3]) - 1);
                        SETPROJ(w[i + 2], PROJ(w[i + 3]));
                    }
                    if (VIEW(w[i + 3]))
                        SETVIEW(w[i + 2], VIEW(w[i + 3]));
                    if (VIEW(w[i + 3]) != 0)
                        SETVIEW(w[i + 2], VIEW(w[i + 3]));
                }
                break;
            case SpvOpVectorShuffle:
                if (wc >= 6 &&
                    w[i + 2] < m->value_capacity &&
                    w[i + 3] < m->value_capacity)
                {
                    SETMAT(w[i + 2], MAT(w[i + 3]));
                    if (PROJ(w[i + 3]))
                        SETPROJ(w[i + 2], PROJ(w[i + 3]));
                    if (VIEW(w[i + 3]))
                        SETVIEW(w[i + 2], VIEW(w[i + 3]));
                }
                if(wc>=9&&(is_screen_value(m,w[i+3])||is_screen_value(m,w[i+4]))&&(w[i+5]>=2||w[i+6]>=2||w[i+7]>=2||w[i+8]>=2))
                {
                    m->screen_has_zw_use=true;
                    STEREO_LOG("SCREEN_ZW_USE result=%u src0=%u src1=%u selectors=%u,%u,%u,%u",w[i+2],w[i+3],w[i+4],w[i+5],w[i+6],w[i+7],w[i+8]);
                }
                break;
            case SpvOpCompositeConstruct:
                if (wc >= 5 &&
                    w[i + 2] < m->value_capacity)
                {
                    uint8_t matrix = 0;
                    uint8_t proj = 0;
                    uint8_t view = 0;
                    for (uint32_t k = 3; k < wc; ++k)
                    {
                        uint32_t id = w[i + k];
                        if (id >= m->value_capacity)
                            continue;
                        matrix |= MAT(id);
                        if (!proj && PROJ(id))
                            proj = PROJ(id);
                        if (!view && VIEW(id))
                            view = VIEW(id);
                    }
                    SETMAT(w[i + 2], matrix);
                    if (proj)
                        SETPROJ(w[i + 2], proj);
                    if (view)
                        SETVIEW(w[i + 2], view);
                }
                break;
            case SpvOpCapability:
                if(wc>=2&&w[i+1]==SpvCapabilityMultiView) m->has_mv_cap=true;
                break;
            case SpvOpEntryPoint:
                if(wc>=3){
                    uint32_t e=w[i+1];
                    STEREO_LOG(
                        "exec_model=%u",
                        (int)e);
                    if(e==SpvExecVertex||e==SpvExecTessEval||e==SpvExecGeometry||e==SpvExecMeshEXT)
                    {
                        m->is_patchable=true;
                        m->exec_model=(int)e;
                        m->entry_function = w[i+2];
                    }
                    else if (e == SpvExecutionModelRayGenerationKHR)
                    {
                        m->exec_model = (int)e;
                        m->entry_function = w[i + 2];
                    }
                }
                break;
            case SpvOpExecutionMode:
                if(wc>=3&&w[i+1]==m->entry_function)
                {
                    if(w[i+2]==SpvExecutionModeInputPoints)m->geometry_input_mode=w[i+2];
                    else if(w[i+2]==SpvExecutionModeOutputTriangleStrip)m->geometry_output_mode=w[i+2];
                    else if(w[i+2]==SpvExecutionModeOutputVertices&&wc>=4)m->geometry_output_vertices=w[i+3];
                }
                break;
            case SpvOpTypeFloat:
                if(wc==3&&w[i+2]==32) m->ft=w[i+1];
                break;
            case SpvOpTypeVector:
                if(wc==4&&w[i+2]==m->ft)
                {
                    if(w[i+3]==2)
                        m->v2t=w[i+1];
                    else if(w[i+3]==4)
                        m->v4t=w[i+1];
                }
                break;
            case SpvOpTypeInt:
                if (wc == 4 && w[i + 2] == 32)
                {
                    if (w[i + 3] == 1)
                    {
                        m->it = w[i + 1];
                    }
                    else
                    {
                        m->ut = w[i + 1];
                    }
                }
                break;
            case SpvOpTypeBool:
                if (wc >= 2 && !m->bt_type)
                    m->bt_type = w[i + 1];
                break;
            case SpvOpTypeMatrix:
                if (wc >= 4)
                {
                    if (w[i + 1] < m->value_capacity)
                        SETTYPE(w[i + 1], 1);
                }
                break;
            case SpvOpTypeStruct:
                if (wc >= 3)
                {
                    uint8_t matrix = 0;
                    for (uint32_t k = 2; k < wc; ++k)
                    {
                        if (w[i + k] < m->value_capacity &&
                            TYPE(w[i + k]))
                        {
                            matrix = 1;
                            break;
                        }
                    }
                    if (w[i + 1] < m->value_capacity)
                        SETTYPE(w[i + 1], matrix);
                    if (matrix)
                    {
                        STEREO_LOG(
                            "PROJ_STRUCT type=%u (previous=%u)",
                            w[i+1],
                            m->proj_struct_type);
                        m->proj_struct_type = w[i+1];
                    }
                }
                break;
            case SpvOpTypeArray:
                if (wc >= 4)
                {
                    STEREO_LOG(
                        "FS_TYPE_ARRAY id=%u elem=%u len=%u",
                        w[i + 1],
                        w[i + 2],
                        w[i + 3]);
                    if (m->exec_model == SpvExecMeshEXT &&
                        w[i + 2] == m->mesh_per_vertex_type)
                    {
                        m->mesh_vertices_type = w[i + 1];
                        STEREO_LOG(
                            "MESH_VERTICES_ARRAY type=%u elem=%u",
                            m->mesh_vertices_type,
                            m->mesh_per_vertex_type);
                    }
                }
                break;
            case SpvOpTypeRuntimeArray:
                break;
            case SpvOpTranspose:
                if (wc >= 4 &&
                    w[i + 2] < m->value_capacity &&
                    w[i + 3] < m->value_capacity)
                {
                    SETMAT(w[i + 2], MAT(w[i + 3]));
                    if (PROJ(w[i + 3]))
                        SETPROJ(w[i + 2], PROJ(w[i + 3]));
                    if (VIEW(w[i + 3]))
                        SETVIEW(w[i + 2], VIEW(w[i + 3]));
                }
                break;
            case SpvOpMatrixTimesVector:
            case SpvOpMatrixTimesMatrix:
                m->has_matrix_ops = true;
                /* fall through */
            case SpvOpVectorTimesScalar:
            case SpvOpVectorTimesMatrix:
            case SpvOpMatrixTimesScalar:
                if (op == SpvOpVectorTimesMatrix)
                    m->has_vector_matrix_ops = true;
                if (wc >= 5)
                {
                    if (w[i + 2] < m->value_capacity)
                    {
                        uint32_t a = w[i + 3];
                        uint32_t b = w[i + 4];
                        uint8_t proj_a = PROJ(a);
                        uint8_t proj_b = PROJ(b);
                        uint8_t view_a = VIEW(a);
                        uint8_t view_b = VIEW(b);
                        if (op == SpvOpMatrixTimesVector || op == SpvOpMatrixTimesMatrix)
                        {
                            STEREO_LOG(
                                "FS_MATRIX_MUL op=%s result=%u a=%u b=%u proj_a=%u proj_b=%u view_a=%u view_b=%u",
                                spv_op_name(op),
                                w[i + 2],
                                a,
                                b,
                                proj_a,
                                proj_b,
                                view_a,
                                view_b);
                        }
                        if ((proj_a || proj_b) &&
                            (op == SpvOpMatrixTimesVector ||
                             op == SpvOpMatrixTimesMatrix))
                        {
                            uint8_t proj = proj_a ? proj_a : proj_b;
                            m->proj_member_mask |= 1u << (proj - 1);
                            m->proj_mtv_count++;
                            STEREO_LOG(
                                "PROJ_MTV result=%u matrix=%u vector=%u member=%u mask=0x%X count=%u",
                                w[i + 2],
                                a,
                                b,
                                proj - 1,
                                m->proj_member_mask,
                                m->proj_mtv_count);
                        }
                        /* Do not automatically propagate projection provenance through
                         * MatrixTimesVector.
                         *
                         * Many fragment shaders (SSAO, SSR, depth reconstruction) multiply
                         * arbitrary vectors by the projection matrix without producing clip
                         * coordinates.
                         *
                         * Let later consumers decide whether this multiplication is actually
                         * part of a projection chain.
                         */
                        //if (proj_a || proj_b)
                        //    SETPROJ(w[i + 2], proj_a ? proj_a : proj_b);
                        if (view_a || view_b)
                            SETVIEW(w[i + 2], view_a ? view_a : view_b);
                        SETMAT(w[i + 2], 1);
                    }
                }
                break;
            case SpvOpCopyObject:
            case SpvOpBitcast:
                if (wc >= 4 &&
                    w[i + 2] < m->value_capacity &&
                    w[i + 3] < m->value_capacity)
                {
                    SETMAT(w[i + 2], MAT(w[i + 3]));
                    if (PROJ(w[i + 3]))
                        SETPROJ(w[i + 2], PROJ(w[i + 3]));
                    if (VIEW(w[i + 3]))
                        SETVIEW(w[i + 2], VIEW(w[i + 3]));
                }
                break;
            case SpvOpExtInst:
                if (wc >= 7 &&
                    w[i + 2] < m->value_capacity)
                {
                    uint8_t matrix = 0;
                    uint8_t proj = 0;
                    uint8_t view = 0;
                    for (uint32_t k = 5; k < wc; ++k)
                    {
                        uint32_t id = w[i + k];
                        if (id >= m->value_capacity)
                            continue;
                        matrix |= MAT(id);
                        if (!proj && PROJ(id))
                            proj = PROJ(id);
                        if (!view && VIEW(id))
                            view = VIEW(id);
                    }
                    SETMAT(w[i + 2], matrix);
                    if (proj)
                        SETPROJ(w[i + 2], proj);
                    if (view)
                        SETVIEW(w[i + 2], view);
                }
                break;
            case SpvOpFAdd:
            case SpvOpFSub:
            case SpvOpFMul:
            case SpvOpFDiv:
                if (wc >= 5 &&
                    w[i + 2] < m->value_capacity)
                {
                    SETMAT(
                        w[i + 2],
                        matrix_or2(m, w[i + 4], w[i + 5]));
                    if (PROJ(w[i + 4]))
                        SETPROJ(w[i + 2], PROJ(w[i + 4]));
                    else if (PROJ(w[i + 5]))
                        SETPROJ(w[i + 2], PROJ(w[i + 5]));
                    if (VIEW(w[i + 4]))
                        SETVIEW(w[i + 2], VIEW(w[i + 4]));
                    else if (VIEW(w[i + 5]))
                        SETVIEW(w[i + 2], VIEW(w[i + 5]));
                }
                break;
            case SpvOpSelect:
                if (wc >= 6 &&
                    w[i + 2] < m->value_capacity)
                {
                    SETMAT(
                        w[i + 2],
                        matrix_or2(m, w[i + 4], w[i + 5]));
                    if (PROJ(w[i + 4]))
                        SETPROJ(w[i + 2], PROJ(w[i + 4]));
                    else if (PROJ(w[i + 5]))
                        SETPROJ(w[i + 2], PROJ(w[i + 5]));
                    if (VIEW(w[i + 4]))
                        SETVIEW(w[i + 2], VIEW(w[i + 4]));
                    else if (VIEW(w[i + 5]))
                        SETVIEW(w[i + 2], VIEW(w[i + 5]));
                }
                break;
            case SpvOpFunctionCall:
                break;
            case SpvOpCompositeInsert:
                if (wc >= 6 &&
                    w[i + 2] < m->value_capacity)
                {
                    uint8_t matrix = 0;
                    uint8_t proj = 0;
                    uint8_t view = 0;
                    if (w[i + 3] < m->value_capacity)
                    {
                        matrix |= MAT(w[i + 3]);
                        if (PROJ(w[i + 3]))
                            proj = PROJ(w[i + 3]);
                        if (VIEW(w[i + 3]))
                            view = VIEW(w[i + 3]);
                    }
                    if (w[i + 4] < m->value_capacity)
                    {
                        matrix |= MAT(w[i + 4]);
                        if (!proj && PROJ(w[i + 4]))
                            proj = PROJ(w[i + 4]);
                        if (!view && VIEW(w[i + 4]))
                            view = VIEW(w[i + 4]);
                    }
                    SETMAT(w[i + 2], matrix);
                    if (proj)
                        SETPROJ(w[i + 2], proj);
                    if (view)
                        SETVIEW(w[i + 2], view);
                }
                break;
            case SpvOpTypePointer:
                if (wc >= 4)
                {
                if (TYPE(w[i + 3]))
                {
                SETPTR(w[i + 1], 1);
                }
                if (w[i+3] == m->proj_struct_type)
                {
                    STEREO_LOG(
                        "PROJ_PTR ptr=%u struct=%u",
                        w[i+1],
                        w[i+3]);
                    m->proj_ptr_type = w[i+1];
                }
                if (m->exec_model == SpvExecMeshEXT &&
                    w[i + 2] == SpvStorageOutput &&
                    w[i + 3] == m->mesh_vertices_type)
                {
                    m->mesh_vertices_ptr_type = w[i + 1];
                    STEREO_LOG(
                        "MESH_VERTICES_POINTER ptr=%u array_type=%u",
                        m->mesh_vertices_ptr_type,
                        m->mesh_vertices_type);
                }
                if (w[i + 2] == SpvStorageOutput &&
                m->v4t &&
                w[i + 3] == m->v4t)
                {
                m->ptr_out_v4 = w[i + 1];
                if (m->exec_model == SpvExecMeshEXT &&
                    w[i + 2] == SpvStorageOutput &&
                    m->mesh_vertices_type &&
                    w[i + 3] == m->mesh_vertices_type)
                {
                    m->mesh_vertices_var = w[i + 2];
                    m->mesh_vertices_ptr_type = w[i + 1];
                    STEREO_LOG(
                        "MESH_VERTICES_POINTER ptr=%u array=%u",
                        w[i + 1],
                        m->mesh_vertices_type);
                }
                }
                if (w[i + 2] == SpvStorageInput)
                {
                    STEREO_LOG(
                        "VS_INPUT_POINTER ptr=%u pointeeType=%u",
                        w[i + 1],
                        w[i + 3]);
                    if (m->v2t &&
                        w[i + 3] == m->v2t)
                    {
                        m->ptr_in_v2 = w[i + 1];
                    }
                    if (m->it &&
                        w[i + 3] == m->it)
                    {
                        STEREO_LOG(
                            "VS_INT_POINTER ptr=%u",
                            w[i + 1]);
                        m->ptr_in_int = w[i + 1];
                    }
                }
                }
                break;
            case SpvOpVariable:
                if (wc >= 4)
                {
                    if (w[i + 3] == SpvStorageClassUniform ||
                        w[i + 3] == SpvStorageClassStorageBuffer ||
                        w[i + 3] == SpvStorageClassPushConstant)
                        m->has_buffer_var = true;
                    if (w[i + 3] == SpvStorageInput)
                    {
                        for (uint32_t lk = 0; lk < m->loc_id_count; ++lk)
                        {
                            if (m->loc_ids[lk] == w[i + 2])
                            {
                                m->has_vertex_attr = true;
                                break;
                            }
                        }
                    }
                }
                if (wc >= 4 &&
                    w[i + 1] < m->value_capacity &&
                    w[i + 2] < m->value_capacity &&
                    PTR(w[i + 1]))
                {
                    SETPTR(w[i + 2], 1);
                }
                if (m->exec_model == SpvExecMeshEXT &&
                    m->mesh_vertices_type &&
                    w[i + 3] == SpvStorageOutput &&
                    PTR(w[i + 1]))
                {
                    if (w[i + 1] == m->pos_ptr_type ||
                        w[i + 1] == m->mesh_vertices_ptr_type)
                    {
                        STEREO_LOG(
                            "MESH_VERTICES_VAR var=%u ptr=%u array=%u",
                            w[i + 2],
                            w[i + 1],
                            m->mesh_vertices_type);
                    }
                }
                if (w[i+1] == m->proj_ptr_type &&
                    w[i+3] == SpvStorageClassUniform)
                {
                    STEREO_LOG(
                        "PROJ_VAR_CANDIDATE var=%u ptr=%u previous=%u",
                        w[i+2],
                        w[i+1],
                        m->proj_var);
                    m->proj_var = w[i+2];
                }
                if (m->exec_model == SpvExecMeshEXT &&
                    w[i + 3] == SpvStorageOutput &&
                    w[i + 1] == m->mesh_vertices_ptr_type)
                {
                    m->mesh_vertices_var = w[i + 2];
                    STEREO_LOG(
                        "MESH_VERTICES_VAR var=%u ptr=%u",
                        m->mesh_vertices_var,
                        m->mesh_vertices_ptr_type);
                }
                if (w[i + 3] == SpvStorageInput)
                {
                    STEREO_LOG(
                        "VS_INPUT_VARIABLE var=%u ptr=%u",
                        w[i + 2],
                        w[i + 1]);
                    if (m->ptr_in_v2 &&
                        w[i + 1] == m->ptr_in_v2)
                    {
                        m->has_v2_position_input = true;
                    }
                }
                break;
            case SpvOpDecorate:
                if (wc >= 4 &&
                    w[i+2] == SpvDecorationLocation &&
                    m->loc_id_count < 64)
                {
                    m->loc_ids[m->loc_id_count++] = w[i+1];
                }
                if (wc >= 4)
                {
                    if (w[i+2] == SpvDecorationDescriptorSet &&
                        w[i+1] == m->proj_var)
                    {
                        m->proj_set = w[i+3];
                    }
                    if (w[i+2] == SpvDecorationBinding &&
                        w[i+1] == m->proj_var)
                    {
                        m->proj_binding = w[i+3];
                    }
                }
                if(wc>=4&&w[i+2]==SpvDecorationLocation&&w[i+3]==0)
                {
                    if(m->location0_count<16)
                        m->location0_vars[m->location0_count++]=w[i+1];
                }
                if(wc>=4&&w[i+2]==SpvDecorationLocation&&m->exec_model==SpvExecGeometry&&m->geometry_input_var_count<32)
                {
                    m->geometry_input_vars[m->geometry_input_var_count++]=w[i+1];
                }
                if(wc>=4&&w[i+2]==SpvDecorationBuiltIn){
                    if(w[i+3]==SpvBuiltInPosition&&!m->pos_is_block)
                        m->pos_var=w[i+1];
                    if(w[i+3]==SpvBuiltInViewIndex) {
                        m->view_var = w[i+1];
                        m->has_viewindex_builtin = true;
                    }
                } break;
            case SpvOpMemberDecorate:
                if (wc >= 5 &&
                    w[i+3] == SpvDecorationBuiltIn &&
                    w[i+4] == SpvBuiltInPosition)
                {
                    bool known_block = false;
                    for (uint32_t k = 0; k < m->pos_block_count; ++k)
                    {
                        if (m->pos_block_type[k] == w[i+1])
                            known_block = true;
                    }
                    if (!known_block && m->pos_block_count < 8)
                        m->pos_block_type[m->pos_block_count++] = w[i+1];
                    m->pos_member_idx = w[i+2];
                    m->pos_is_block   = true;
                    m->pos_var        = 0;
                    m->pos_ptr_type   = 0;
                    if (m->exec_model == SpvExecMeshEXT)
                    {
                        m->mesh_per_vertex_type = w[i+1];
                        m->mesh_position_member = w[i+2];
                        m->mesh_position_found = true;
                        STEREO_LOG(
                            "MESH_POSITION_MEMBER struct=%u member=%u",
                            m->mesh_per_vertex_type,
                            m->mesh_position_member);
                    }
                }
                break;
            case SpvOpFunction:
                if (!m->fn_word)
                    m->fn_word = i;
                if (wc >= 3)
                    current_function = w[i+2];
                break;
            case SpvOpFunctionEnd:
                current_function = 0;
                break;
            case SpvOpEmitVertex:
                m->emit_count++;
                m->has_emit_vertex = true;
                break;
            case SpvOpStore:
                if (wc >= 3 &&
                    w[i + 1] == m->pos_var)
                {
                    if (current_function &&
                        !m->position_function)
                    {
                        m->position_function = current_function;
                    }
                    uint32_t source = w[i + 2];
                    if (source >= m->value_capacity ||
                        !MAT(source))
                    {
                        m->has_direct_position_write = true;
                    }
                }
                break;
            }
        } else {
            if(op==SpvOpTypePointer && wc>=4 &&
               w[i+2]==SpvStorageOutput)
            {
                for(uint32_t k=0;k<m->pos_block_count;k++)
                {
                    if(w[i+3]==m->pos_block_type[k])
                    {
                        m->pos_ptr_type=w[i+1];
                        break;
                    }
                }
            }
            if(op==SpvOpVariable&&wc>=4&&w[i+3]==SpvStorageOutput)
            {
                if(m->pos_ptr_type &&
                   w[i+1]==m->pos_ptr_type)
                {
                    m->pos_var=w[i+2];
                }
            }
        }
        i+=wc;
    }
    if(m->exec_model==SpvExecGeometry)
    {
        STEREO_LOG("GS_SIGNATURE_FINAL entry=%u inputs=%u emits=%u modes=%u,%u vertices=%u",m->entry_function,m->geometry_location_count,m->emit_count,m->geometry_input_mode,m->geometry_output_mode,m->geometry_output_vertices);
    }
}

static void count_geometry_inputs(SpvMod *m)
{
    const uint32_t *w=m->words;
    uint32_t input_count=0;
    uint32_t location_count=0;
    uint32_t variable_ops=0;
    uint32_t decorate_ops=0;
    uint32_t input_vars=0;
    uint32_t location_decorations=0;
    m->geometry_location_count=0;
    uint32_t locations[32];
    for(size_t i=5;i<m->count;)
    {
        uint32_t op=w[i]&0xffff,wc=w[i]>>16;
        if(!wc||i+wc>m->count)break;
        if(op==SpvOpDecorate&&wc>=4&&w[i+2]==SpvDecorationLocation&&location_count<32)
            locations[location_count++]=w[i+1];
        i+=wc;
    }
    for(size_t i=5;i<m->count;)
    {
        uint32_t op=w[i]&0xffff,wc=w[i]>>16;
        if(!wc||i+wc>m->count)break;
        if(op==SpvOpVariable&&wc>=4&&w[i+3]==SpvStorageInput)
        {
            for(uint32_t k=0;k<location_count;k++)
            {
                if(locations[k]==w[i+2])
                {
                    m->geometry_location_count++;
                    break;
                }
            }
        }
        i+=wc;
    }
    STEREO_LOG("GS_INPUT_SCAN hash=%016llx words=%zu var_ops=%u input_vars=%u decorate_ops=%u location_decorations=%u unique_inputs=%u unique_locations=%u matched=%u first_word=0x%08x", (unsigned long long)hash_spv(m->words,m->count),m->count,variable_ops,input_vars,decorate_ops,location_decorations,0,location_count,m->geometry_location_count,m->words[0]);
}

static void spv_scan(SpvMod *m)
{
    /* First pass: discover decorations/types. */
    do_scan(m, false);
    /*
    * Run again now that block Position info is known.
    * Some TES shaders declare OpTypePointer before
    * OpMemberDecorate(BuiltIn Position).
    */
    do_scan(m, false);
    if (m->pos_is_block)
    {
        do_scan(m, true);
    }
    if(m->exec_model==SpvExecGeometry)
        count_geometry_inputs(m);
    STEREO_LOG(
        "SCAN hash=%016llx exec=%u matrix=%u proj=%u dot=%u direct=%u emit=%u pos=%u block=%u",
        (unsigned long long)hash_spv(m->words, m->count),
        m->exec_model,
        m->has_matrix_ops,
        m->proj_found,
        m->dot_count,
        m->has_direct_position_write,
        m->emit_count,
        m->pos_var,
        m->pos_is_block);
}

/* Vertex shader that has user vertex attributes but never reads a uniform/storage/push
 * buffer and has no matrix/dot math: it cannot apply a camera/projection transform, so
 * its vertices are already in clip/screen space (HUD, text, menu sprites).  Works on any
 * module without hash/binding knowledge; world geometry always reads transform data. */
static bool spv_vs_unprojected_attr_only(const SpvMod *m)
{
    return m->exec_model == SpvExecVertex &&
           m->has_vertex_attr &&
           !m->has_buffer_var &&
           !m->has_matrix_ops &&
           !m->has_vector_matrix_ops &&
           m->dot_count == 0 &&
           !m->proj_found &&
           !m->has_emit_vertex;
}

uint64_t hash_spv(const uint32_t *data, size_t words)
{
    uint64_t h = 1469598103934665603ULL; // FNV offset basis
    for (size_t i = 0; i < words; i++) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

StereoPipelineInfo *
find_pipeline_info(
    StereoDevice *sd,
    VkPipeline pipeline)
{
    for (uint32_t i = 0; i < sd->pipeline_info_count; i++)
    {
        if (sd->pipeline_info[i].pipeline == pipeline)
            return &sd->pipeline_info[i];
    }

    return NULL;
}

VkPipeline
lookup_bound_pipeline(
    StereoDevice *sd,
    VkCommandBuffer cb)
{
    for (uint32_t i = 0; i < sd->cb_track_count; i++)
    {
        if (sd->cb_track[i].cb == cb)
            return sd->cb_track[i].pipeline;
    }

    return VK_NULL_HANDLE;
}

StereoDevice *
stereo_device_from_command_buffer(
    VkCommandBuffer cb)
{
    extern StereoDevice g_devices[];
    extern uint32_t g_device_count;

    for (uint32_t d = 0; d < g_device_count; d++)
    {
        StereoDevice *sd = &g_devices[d];

        for (uint32_t i = 0; i < sd->cb_track_count; i++)
        {
            if (sd->cb_track[i].cb == cb)
                return sd;
        }
    }

    return NULL;
}

void
remember_bound_pipeline(
    StereoDevice *sd,
    VkCommandBuffer cb,
    VkPipeline pipe)
{
    for (uint32_t i = 0; i < sd->cb_track_count; i++)
        {
        if (sd->cb_track[i].cb == cb)
        {
            sd->cb_track[i].pipeline = pipe;
            return;
            }
        }
        if (sd->cb_track_count >= MAX_CB_TRACK)
            return;
        CHECK_ARRAY_COUNT(sd->cb_track_count, MAX_CB_TRACK, "cb_track_count");
        uint32_t idx = sd->cb_track_count++;
        sd->cb_track[idx].cb = cb;
        sd->cb_track[idx].pipeline = pipe;
        sd->cb_track[idx].render_pass = VK_NULL_HANDLE;
        sd->cb_track[idx].framebuffer = VK_NULL_HANDLE;
        sd->cb_track[idx].subpass = 0;
}

void
remember_begin_renderpass(
    StereoDevice *sd,
    VkCommandBuffer cb,
    VkRenderPass rp,
    uint32_t subpass)
{
    for (uint32_t i = 0; i < sd->cb_track_count; i++)
    {
        if (sd->cb_track[i].cb == cb)
        {
            sd->cb_track[i].render_pass = rp;
            sd->cb_track[i].subpass = subpass;
            return;
        }
    }
    if (sd->cb_track_count >= MAX_CB_TRACK)
    return;
    CHECK_ARRAY_COUNT(sd->cb_track_count, MAX_CB_TRACK, "cb_track_count");
    uint32_t idx = sd->cb_track_count++;
    sd->cb_track[idx].cb = cb;
    sd->cb_track[idx].pipeline = VK_NULL_HANDLE;
    sd->cb_track[idx].render_pass = rp;
    sd->cb_track[idx].framebuffer = VK_NULL_HANDLE;
    sd->cb_track[idx].subpass = subpass;
}

VkRenderPass
lookup_bound_renderpass(
    StereoDevice *sd,
    VkCommandBuffer cb)
{
    for (uint32_t i = 0; i < sd->cb_track_count; i++)
    {
        if (sd->cb_track[i].cb == cb)
            return sd->cb_track[i].render_pass;
    }

    return VK_NULL_HANDLE;
}

VkFramebuffer
lookup_bound_framebuffer(
    StereoDevice *sd,
    VkCommandBuffer cb)
{
    for (uint32_t i = 0; i < sd->cb_track_count; i++)
    {
        if (sd->cb_track[i].cb == cb)
            return sd->cb_track[i].framebuffer;
    }

    return VK_NULL_HANDLE;
}

static StereoPipelineInfo *
add_pipeline_info(
    StereoDevice *sd)
{
    if (sd->pipeline_info_count >= sd->pipeline_info_capacity)
    {
        uint32_t new_cap =
            sd->pipeline_info_capacity ?
            sd->pipeline_info_capacity * 2 :
            128;
        StereoPipelineInfo *new_array =
            realloc(
            sd->pipeline_info,
            sizeof(*new_array) * new_cap);
        if (!new_array)
            return NULL;
        sd->pipeline_info = new_array;
        sd->pipeline_info_capacity = new_cap;
    }
    CHECK_ARRAY_COUNT(sd->pipeline_info_count, sd->pipeline_info_capacity, "pipeline_info_count");
    StereoPipelineInfo *info =
        &sd->pipeline_info[sd->pipeline_info_count++];
    memset(info, 0, sizeof(*info));
    return info;
}

/* ── Stereo offset injection body ────────────────────────────────────────── */
typedef struct {
    SpvMod *m;
    bool have_view;
    /* Provenance */
    bool has_projection_path;
    bool has_view_path;
    uint32_t uv4;
    uint32_t uint_;
    uint32_t ut;
    uint32_t bt;
    uint32_t cz;
    uint32_t cf0;
    uint32_t cf1;
    uint32_t cl;
    uint32_t cr;
    uint32_t cc;
    uint32_t projection_mode;
    uint32_t bg_expand;
    float lo_dbg;
    float ro_dbg;
    bool force_far_depth;
    bool procedural_sky;
    uint32_t dyn_ptr_t;     /* PhysicalStorageBuffer ptr-to-vec4 type; 0 = baked constants */
    uint32_t dyn_addr_c0;   /* uvec2 constant: UBO address      -> {left,right,conv,invconv} (OpBitcast uvec2 -> PSB ptr) */
    uint32_t dyn_addr_c1;   /* uvec2 constant: UBO address + 16 -> {proj,bg_expand,..}      */
    StereoDebugCtx *dbg;
} BodyCtx;

typedef struct StereoDebugCtx {
    uint32_t pipeline_index;
    VkRenderPass render_pass;
    bool is_multiview;
    uint32_t stage;
    uint32_t vertex_binding_count;
    uint32_t is_quad;
    VkBool32 has_proj_ubo;
    uint32_t proj_set;
    uint32_t proj_binding;
    uint32_t proj_member_mask;
    uint32_t proj_var;
    bool has_matrix_ops;
    bool direct_position_write;
    bool has_dynamic_rendering;
    uint32_t color_attachment_count;
    VkFormat color_attachment0_format;
    VkFormat depth_attachment_format;
    VkBool32 depth_test_enable;
    VkBool32 depth_write_enable;
    VkPrimitiveTopology topology;
} StereoDebugCtx;

static uint32_t
spirv_get_result_id(uint32_t op, const uint32_t *ins, uint32_t wc)
{
    if (!ins)
        return 0;
    if (op == SpvOpLabel ||
        op == SpvOpTypeVoid ||
        op == SpvOpTypeBool ||
        op == SpvOpTypeInt ||
        op == SpvOpTypeFloat ||
        op == SpvOpTypeVector ||
        op == SpvOpTypeMatrix ||
        op == SpvOpTypeImage ||
        op == SpvOpTypeSampler ||
        op == SpvOpTypeSampledImage ||
        op == SpvOpTypeArray ||
        op == SpvOpTypeRuntimeArray ||
        op == SpvOpTypeStruct ||
        op == SpvOpTypeOpaque ||
        op == SpvOpTypePointer ||
        op == SpvOpTypeFunction)
    {
        return wc >= 2 ? ins[1] : 0;
    }
    if (op == SpvOpConstantTrue ||
        op == SpvOpConstantFalse ||
        op == SpvOpConstant ||
        op == SpvOpConstantComposite ||
        op == SpvOpConstantNull ||
        op == SpvOpSpecConstantTrue ||
        op == SpvOpSpecConstantFalse ||
        op == SpvOpSpecConstant ||
        op == SpvOpSpecConstantComposite ||
        op == SpvOpVariable ||
        op == SpvOpLoad ||
        op == SpvOpAccessChain ||
        op == SpvOpInBoundsAccessChain ||
        op == SpvOpPtrAccessChain ||
        op == SpvOpCompositeConstruct ||
        op == SpvOpCompositeExtract ||
        op == SpvOpCompositeInsert ||
        op == SpvOpCopyObject ||
        op == SpvOpTranspose ||
        op == SpvOpVectorExtractDynamic ||
        op == SpvOpVectorInsertDynamic ||
        op == SpvOpVectorShuffle ||
        op == SpvOpMatrixTimesScalar ||
        op == SpvOpVectorTimesScalar ||
        op == SpvOpMatrixTimesVector ||
        op == SpvOpVectorTimesMatrix ||
        op == SpvOpMatrixTimesMatrix ||
        op == SpvOpIAddCarry ||
        op == SpvOpISubBorrow ||
        op == SpvOpUMulExtended ||
        op == SpvOpSMulExtended ||
        op == SpvOpSNegate ||
        op == SpvOpFNegate ||
        op == SpvOpIAdd ||
        op == SpvOpFAdd ||
        op == SpvOpISub ||
        op == SpvOpFSub ||
        op == SpvOpIMul ||
        op == SpvOpFMul ||
        op == SpvOpUDiv ||
        op == SpvOpSDiv ||
        op == SpvOpFDiv ||
        op == SpvOpUMod ||
        op == SpvOpSRem ||
        op == SpvOpSMod ||
        op == SpvOpFRem ||
        op == SpvOpFMod ||
        op == SpvOpVectorTimesScalar ||
        op == SpvOpShiftRightLogical ||
        op == SpvOpShiftRightArithmetic ||
        op == SpvOpShiftLeftLogical ||
        op == SpvOpBitwiseOr ||
        op == SpvOpBitwiseXor ||
        op == SpvOpBitwiseAnd ||
        op == SpvOpNot ||
        op == SpvOpBitFieldInsert ||
        op == SpvOpBitFieldSExtract ||
        op == SpvOpBitFieldUExtract ||
        op == SpvOpBitReverse ||
        op == SpvOpBitCount ||
        op == SpvOpAny ||
        op == SpvOpAll ||
        op == SpvOpIsNan ||
        op == SpvOpIsInf ||
        op == SpvOpIsFinite ||
        op == SpvOpIsNormal ||
        op == SpvOpSignBitSet ||
        op == SpvOpLessOrGreater ||
        op == SpvOpOrdered ||
        op == SpvOpUnordered ||
        op == SpvOpLogicalEqual ||
        op == SpvOpLogicalNotEqual ||
        op == SpvOpLogicalOr ||
        op == SpvOpLogicalAnd ||
        op == SpvOpLogicalNot ||
        op == SpvOpSelect ||
        op == SpvOpIEqual ||
        op == SpvOpINotEqual ||
        op == SpvOpUGreaterThan ||
        op == SpvOpSGreaterThan ||
        op == SpvOpUGreaterThanEqual ||
        op == SpvOpSGreaterThanEqual ||
        op == SpvOpULessThan ||
        op == SpvOpSLessThan ||
        op == SpvOpULessThanEqual ||
        op == SpvOpSLessThanEqual ||
        op == SpvOpFOrdEqual ||
        op == SpvOpFUnordEqual ||
        op == SpvOpFOrdNotEqual ||
        op == SpvOpFUnordNotEqual ||
        op == SpvOpFOrdLessThan ||
        op == SpvOpFUnordLessThan ||
        op == SpvOpFOrdGreaterThan ||
        op == SpvOpFUnordGreaterThan ||
        op == SpvOpFOrdLessThanEqual ||
        op == SpvOpFUnordLessThanEqual ||
        op == SpvOpFOrdGreaterThanEqual ||
        op == SpvOpFUnordGreaterThanEqual ||
        op == SpvOpConvertSToF ||
        op == SpvOpConvertUToF ||
        op == SpvOpFConvert ||
        op == SpvOpQuantizeToF16 ||
        op == SpvOpConvertFToS ||
        op == SpvOpConvertFToU ||
        op == SpvOpSatConvertSToU ||
        op == SpvOpSatConvertUToS ||
        op == SpvOpConvertPtrToU ||
        op == SpvOpConvertUToPtr ||
        op == SpvOpBitcast ||
        op == SpvOpSConvert ||
        op == SpvOpUConvert ||
        op == SpvOpImageSampleImplicitLod ||
        op == SpvOpImageSampleExplicitLod ||
        op == SpvOpImageSampleDrefImplicitLod ||
        op == SpvOpImageSampleDrefExplicitLod ||
        op == SpvOpImageSampleProjImplicitLod ||
        op == SpvOpImageSampleProjExplicitLod ||
        op == SpvOpImageSampleProjDrefImplicitLod ||
        op == SpvOpImageSampleProjDrefExplicitLod ||
        op == SpvOpImageFetch ||
        op == SpvOpImageGather ||
        op == SpvOpImageDrefGather ||
        op == SpvOpImageRead ||
        op == SpvOpImage ||
        op == SpvOpImageQueryFormat ||
        op == SpvOpImageQueryOrder ||
        op == SpvOpImageQuerySizeLod ||
        op == SpvOpImageQuerySize ||
        op == SpvOpImageQueryLod ||
        op == SpvOpImageQueryLevels ||
        op == SpvOpImageQuerySamples ||
        op == SpvOpSampledImage ||
        op == SpvOpFunction ||
        op == SpvOpFunctionParameter ||
        op == SpvOpFunctionCall ||
        op == SpvOpExtInst ||
        op == SpvOpPhi)
    {
    return wc >= 3 ? ins[2] : 0;
    }
    return 0;
}

static uint32_t spirv_get_value_type(
    const uint32_t *in,
    size_t in_c,
    uint32_t value_id)
{
    if (!in || !value_id)
        return 0;
    for (size_t i = 5; i < in_c;)
    {
        uint32_t wc = in[i] >> 16;
        uint32_t op = in[i] & 0xffff;
        if (!wc || i + wc > in_c)
            break;
        if (spirv_get_result_id(op, &in[i], wc) == value_id)
        {
            if (wc >= 3 &&
                op != SpvOpLabel &&
                op != SpvOpFunction)
                return in[i + 1];
            return 0;
        }
        i += wc;
    }
    return 0;
}

static uint32_t
spirv_get_pointer_pointee_type(
    const uint32_t *in,
    size_t in_c,
    uint32_t id)
{
    uint32_t pointer_type = 0;
    if (!in || in_c < 5 || !id)
        return 0;
    for (size_t i = 5; i < in_c;)
    {
        uint32_t opx = in[i] & 0xffff;
        uint32_t wcx = in[i] >> 16;
        if (!wcx || i + wcx > in_c)
            break;
        if (wcx >= 3 &&
            in[i + 2] == id &&
            (opx == SpvOpVariable ||
                opx == SpvOpAccessChain ||
                opx == SpvOpInBoundsAccessChain ||
                opx == SpvOpPtrAccessChain ||
                opx == SpvOpArrayLength ||
                opx == SpvOpImageTexelPointer))
        {
            pointer_type = in[i + 1];
            break;
        }
        i += wcx;
    }
    if (!pointer_type)
        return 0;
    for (size_t i = 5; i < in_c;)
    {
        uint32_t opx = in[i] & 0xffff;
        uint32_t wcx = in[i] >> 16;
        if (!wcx || i + wcx > in_c)
            break;
        if (opx == SpvOpTypePointer &&
            wcx >= 4 &&
            in[i + 1] == pointer_type)
        {
            STEREO_LOG(
                "VS_PATCH_PTR_TYPE "
                "id=%u "
                "pointerType=%u "
                "storageClass=%u "
                "pointee=%u",
                id,
                in[i + 1],
                in[i + 2],
                in[i + 3]);
            return in[i + 3];
        }
        i += wcx;
    }
    STEREO_LOG(
        "VS_PATCH_PTR_TYPE_MISSING "
        "id=%u "
        "pointerType=%u",
        id,
        pointer_type);
    return 0;
}

static bool
spirv_is_vector_type(
    const uint32_t *in,
    size_t in_c,
    uint32_t type_id,
    uint32_t component_type,
    uint32_t component_count)
{
    if (!in || in_c < 5 || !type_id)
        return false;
    for (size_t i = 5; i < in_c;)
    {
        uint32_t opx = in[i] & 0xffff;
        uint32_t wcx = in[i] >> 16;
        if (!wcx || i + wcx > in_c)
            break;
        if (opx == SpvOpTypeVector &&
            wcx >= 4 &&
            in[i + 1] == type_id)
            return in[i + 2] == component_type &&
        in[i + 3] == component_count;
        i += wcx;
    }
    return false;
}

static uint32_t spirv_find_vector_type(
    const uint32_t *in,
    size_t in_c,
    uint32_t component_type,
    uint32_t component_count)
{
    if (!in || in_c < 5 || !component_type || !component_count)
        return 0;
    for (size_t i=5; i < in_c;)
    {
        uint32_t wc=in[i] >> 16;
        uint32_t op=in[i] & 0xffff;
        if (!wc || i + wc > in_c)
            break;
        if (op == SpvOpTypeVector &&
            wc >= 4 &&
            in[i + 2] == component_type &&
            in[i + 3] == component_count)
            return in[i + 1];
        i += wc;
    }
    return 0;
}

static bool spirv_has_capability(const uint32_t *in, size_t in_c, uint32_t cap)
{
    for (size_t i = 5; i < in_c;)
    {
        uint32_t wc = in[i] >> 16;
        uint32_t op = in[i] & 0xffffu;
        if (!wc || i + wc > in_c || op != SpvOpCapability)
            break;
        if (wc >= 2 && in[i + 1] == cap)
            return true;
        i += wc;
    }
    return false;
}

static uint32_t spirv_find_psb_ptr(const uint32_t *in, size_t in_c, uint32_t pointee)
{
    for (size_t i = 5; i < in_c;)
    {
        uint32_t wc = in[i] >> 16;
        uint32_t op = in[i] & 0xffffu;
        if (!wc || i + wc > in_c)
            break;
        if (op == SpvOpTypePointer && wc >= 4 &&
            in[i + 2] == SpvStorageClassPhysicalStorageBuffer && in[i + 3] == pointee)
            return in[i + 1];
        i += wc;
    }
    return 0;
}

static uint32_t spirv_addressing_model(const uint32_t *in, size_t in_c)
{
    for (size_t i = 5; i < in_c;)
    {
        uint32_t wc = in[i] >> 16;
        uint32_t op = in[i] & 0xffffu;
        if (!wc || i + wc > in_c)
            break;
        if (op == SpvOpMemoryModel && wc >= 3)
            return in[i + 1];
        i += wc;
    }
    return UINT32_MAX;
}

static void emit_body(SpvBuf *out, const BodyCtx *c, uint32_t *nid)
{
    SpvMod *m = c->m;
    uint32_t ch = (*nid)++;
    uint32_t lp = (*nid)++;
    uint32_t pptr;
    if (!m->pos_var || !m->v4t || !m->ft)
        return;
    if (m->pos_is_block && (!c->uv4 || !m->it || !c->cz))
        return;
    /* Eye offsets / convergence: live values from the stereo UBO (read through its buffer
     * device address, updated by hotkeys) or, when unavailable, the baked constants. */
    uint32_t cl_  = c->cl;
    uint32_t cr_  = c->cr;
    uint32_t cc_  = c->cc;
    uint32_t bgx_ = c->bg_expand;
    if (c->dyn_ptr_t)
    {
        uint32_t p0 = (*nid)++, p1 = (*nid)++;
        uint32_t v0 = (*nid)++, v1 = (*nid)++;
        uint32_t dl = (*nid)++, dr = (*nid)++, dc = (*nid)++, db = (*nid)++;
        {
            uint32_t w[] = { op_(SpvOpBitcast, 4), c->dyn_ptr_t, p0, c->dyn_addr_c0 };
            sb_push_n(out, w, 4);
        }
        {
            uint32_t w[] = { op_(SpvOpLoad, 6), m->v4t, v0, p0, SpvMemoryAccessAlignedMask, 16u };
            sb_push_n(out, w, 6);
        }
        {
            uint32_t w[] = { op_(SpvOpBitcast, 4), c->dyn_ptr_t, p1, c->dyn_addr_c1 };
            sb_push_n(out, w, 4);
        }
        {
            uint32_t w[] = { op_(SpvOpLoad, 6), m->v4t, v1, p1, SpvMemoryAccessAlignedMask, 16u };
            sb_push_n(out, w, 6);
        }
        {
            uint32_t w[] = { op_(SpvOpCompositeExtract, 5), m->ft, dl, v0, 0u };
            sb_push_n(out, w, 5);
        }
        {
            uint32_t w[] = { op_(SpvOpCompositeExtract, 5), m->ft, dr, v0, 1u };
            sb_push_n(out, w, 5);
        }
        {
            uint32_t w[] = { op_(SpvOpCompositeExtract, 5), m->ft, dc, v0, 2u };
            sb_push_n(out, w, 5);
        }
        {
            uint32_t w[] = { op_(SpvOpCompositeExtract, 5), m->ft, db, v1, 1u };
            sb_push_n(out, w, 5);
        }
        cl_  = dl;
        cr_  = dr;
        cc_  = dc;
        bgx_ = db;
        STEREO_LOG("VS_DYN_LOAD left=%u right=%u conv=%u bg=%u ptr_t=%u", dl, dr, dc, db, c->dyn_ptr_t);
    }
    if (m->pos_is_block)
    {
        uint32_t mid = (m->pos_member_idx == 0) ? c->cz : (*nid)++;
        if (m->pos_member_idx != 0)
        {
            uint32_t ci[] = {
                op_(SpvOpConstant, 4),
                m->it,
                mid,
                m->pos_member_idx
            };
            sb_push_n(out, ci, 4);
        }
        uint32_t a[] = {
            op_(SpvOpAccessChain, 5),
            c->uv4,
            ch,
            m->pos_var,
            mid
        };
        sb_push_n(out, a, 5);
        pptr = ch;
    }
    else
    {
        pptr = m->pos_var;
    }
    {
        uint32_t w[] = {
            op_(SpvOpLoad, 4),
            m->v4t,
            lp,
            pptr
        };
        sb_push_n(out, w, 4);
    }
    uint32_t lv = c->have_view ? (*nid)++ : 0;
    uint32_t isl = c->have_view ? (*nid)++ : 0;
    uint32_t sel = (*nid)++;
    uint32_t px = (*nid)++;
    uint32_t nx = (*nid)++;
    uint32_t nx2 = (*nid)++;
    uint32_t np = (*nid)++;
    uint32_t pw = c->force_far_depth ? (*nid)++ : 0;
    uint32_t np_far = c->force_far_depth ? (*nid)++ : 0;
    STEREO_LOG(
        "VIEW_PATH "
        "haveView=%u "
        "viewVar=%u "
        "intType=%u "
        "ptrInt=%u "
        "boolType=%u "
        "leftConst=%u "
        "rightConst=%u "
        "convConst=%u",
        c->have_view,
        m->view_var,
        m->it,
        m->ptr_in_int,
        c->bt,
        cl_,
        cr_,
        cc_);
    if (c->have_view && m->view_var && m->it && c->bt)
    {
        {
            STEREO_LOG(
                "VIEW_LOAD "
                "type=%u "
                "ptr=%u "
                "ptrType=%u "
                "signedType=%u "
                "haveView=%u "
                "bt=%u "
                "viewVar=%u",
                m->it,
                m->view_var,
                m->ptr_in_int,
                m->it,
                c->have_view,
                c->bt,
                m->view_var);
            uint32_t w[] = {
                op_(SpvOpLoad, 4),
                m->it,
                lv,
                m->view_var
            };
            sb_push_n(out, w, 4);
        }
        {
            uint32_t w[] = {
                op_(SpvOpIEqual, 5),
                c->bt,
                isl,
                lv,
                c->cz
            };
            sb_push_n(out, w, 5);
        }
        {
            uint32_t w[] = {
                op_(SpvOpSelect, 6),
                m->ft,
                sel,
                isl,
                cr_,
                cl_
            };
            sb_push_n(out, w, 6);
        }
        STEREO_LOG(
            "VIEW_SELECT "
            "viewLoad=%u "
            "isLeft=%u "
            "selectedOffset=%u "
            "leftConst=%u "
            "rightConst=%u",
            lv,
            isl,
            sel,
            cl_,
            cr_);
    }
    else
    {
        sel = cl_;
    }
    {
        uint32_t w[] = {
            op_(SpvOpCompositeExtract, 5),
            m->ft,
            px,
            lp,
            0u
        };
        sb_push_n(out, w, 5);
    }
    if (c->force_far_depth)
    {
        uint32_t w[] = {
            op_(SpvOpCompositeExtract, 5),
            m->ft,
            pw,
            lp,
            3u
        };
        sb_push_n(out, w, 5);
        STEREO_LOG(
            "VS_FAR_DEPTH_W "
            "w=%u "
            "pos=%u",
            pw,
            lp);
    }
    STEREO_LOG(
        "VS_PATCH "
        "mode=%d "
        "posVar=%u "
        "viewVar=%u "
        "block=%u "
        "member=%u "
        "haveView=%u "
        "convConst=%u "
        "leftConst=%u "
        "rightConst=%u",
        c->projection_mode,
        m->pos_var,
        m->view_var,
        m->pos_is_block,
        m->pos_member_idx,
        c->have_view,
        cc_,
        cl_,
        cr_);
    STEREO_LOG(
        "VS_PATCH_IDS "
        "ch=%u "
        "lp=%u "
        "lv=%u "
        "isl=%u "
        "sel=%u "
        "px=%u "
        "nx=%u "
        "nx2=%u "
        "np=%u "
        "mode=%d "
        "pos_var=%u "
        "pptr=%u "
        "view_var=%u "
        "leftConst=%u "
        "rightConst=%u "
        "convConst=%u",
        ch,
        lp,
        lv,
        isl,
        sel,
        px,
        nx,
        nx2,
        np,
        c->projection_mode,
        m->pos_var,
        pptr,
        m->view_var,
        cl_,
        cr_,
        cc_);
    STEREO_LOG(
        "VS_PATCH_IDS "
        "ch=%u "
        "lp=%u "
        "lv=%u "
        "isl=%u "
        "sel=%u "
        "px=%u "
        "nx=%u "
        "nx2=%u "
        "np=%u "
        "mode=%d "
        "pos_var=%u "
        "pptr=%u "
        "view_var=%u "
        "leftConst=%u "
        "rightConst=%u "
        "convConst=%u",
        ch,
        lp,
        lv,
        isl,
        sel,
        px,
        nx,
        nx2,
        np,
        c->projection_mode,
        m->pos_var,
        pptr,
        m->view_var,
        cl_,
        cr_,
        cc_);
    if (c->force_far_depth)
    {
        uint32_t bg_offset = (*nid)++;
        uint32_t bg_x = (*nid)++;
        uint32_t w[] = {
            op_(SpvOpFMul, 5),
            m->ft,
            bg_offset,
            sel,
            cc_
        };
        sb_push_n(out, w, 5);
        if (c->procedural_sky)
        {
            uint32_t bg_scale = (*nid)++;
            {
                uint32_t w2[] = {
                    op_(SpvOpFAdd, 5),
                    m->ft,
                    bg_scale,
                    bgx_,
                    c->cf1
                };
                sb_push_n(out, w2, 5);
            }
            {
                uint32_t w3[] = {
                    op_(SpvOpFMul, 5),
                    m->ft,
                    bg_x,
                    px,
                    bg_scale
                };
                sb_push_n(out, w3, 5);
            }
            {
                uint32_t w4[] = {
                    op_(SpvOpFSub, 5),
                    m->ft,
                    nx2,
                    bg_x,
                    bg_offset
                };
                sb_push_n(out, w4, 5);
            }
            STEREO_LOG(
                "VS_BACKGROUND "
                "x=%u "
                "x2=%u "
                "convergence=%u "
                "stereo_offset=%u "
                "expand=%u "
                "scale=%u "
                "w=%u",
                px,
                nx2,
                cc_,
                bg_offset,
                bgx_,
                bg_scale,
                pw);
        }
        else
        {
            if (!m->has_matrix_ops)
            {
                uint32_t bg_scale = (*nid)++;
                {
                    uint32_t w2[] = {
                        op_(SpvOpFAdd, 5),
                        m->ft,
                        bg_scale,
                        bgx_,
                        c->cf1
                    };
                    sb_push_n(out, w2, 5);
                }
                {
                    uint32_t w3[] = {
                        op_(SpvOpFMul, 5),
                        m->ft,
                        bg_x,
                        px,
                        bg_scale
                    };
                    sb_push_n(out, w3, 5);
                }
                {
                    uint32_t w4[] = {
                        op_(SpvOpFSub, 5),
                        m->ft,
                        nx2,
                        bg_x,
                        bg_offset
                    };
                    sb_push_n(out, w4, 5);
                }
                STEREO_LOG(
                    "VS_BACKGROUND_FLAT "
                    "x=%u "
                    "x2=%u "
                    "convergence=%u "
                    "stereo_offset=%u "
                    "expand=%u "
                    "scale=%u "
                    "w=%u",
                    px,
                    nx2,
                    cc_,
                    bg_offset,
                    bgx_,
                    bg_scale,
                    pw);
            }
            else
            {
                {
                    uint32_t w2[] = {
                        op_(SpvOpFMul, 5),
                        m->ft,
                        bg_x,
                        bg_offset,
                        pw
                    };
                    sb_push_n(out, w2, 5);
                }
                {
                    uint32_t w3[] = {
                        op_(SpvOpFSub, 5),
                        m->ft,
                        nx2,
                        px,
                        bg_x
                    };
                    sb_push_n(out, w3, 5);
                }
                STEREO_LOG(
                    "VS_BACKGROUND_FLAT "
                    "x=%u "
                    "x2=%u "
                    "convergence=%u "
                    "stereo_offset=%u "
                    "w=%u",
                    px,
                    nx2,
                    cc_,
                    bg_offset,
                    pw);
            }
        }
    }
    else
    {
        uint32_t pw = (*nid)++;
        uint32_t convmag = (*nid)++;
        uint32_t tmp = (*nid)++;
        STEREO_LOG(
            "PROJ_PIVOT_IDS "
            "pw=%u "
            "convmag=%u "
            "tmp=%u "
            "px=%u "
            "nx=%u",
            pw,
            convmag,
            tmp,
            px,
            nx);
        {
            uint32_t w[] = {
                op_(SpvOpCompositeExtract, 5),
                m->ft,
                pw,
                lp,
                3u
            };
            sb_push_n(out, w, 5);
        }
        {
            uint32_t w[] = {
                op_(SpvOpFMul, 5),
                m->ft,
                convmag,
                pw,
                cc_
            };
            sb_push_n(out, w, 5);
        }
        {
            uint32_t w[] = {
                op_(SpvOpFMul, 5),
                m->ft,
                tmp,
                sel,
                convmag
            };
            sb_push_n(out, w, 5);
        }
        {
            uint32_t w[] = {
                op_(SpvOpFAdd, 5),
                m->ft,
                nx,
                px,
                sel
            };
            sb_push_n(out, w, 5);
        }
        {
            uint32_t w[] = {
                op_(SpvOpFSub, 5),
                m->ft,
                nx2,
                nx,
                tmp
            };
            sb_push_n(out, w, 5);
        }
    }
    {
        uint32_t w[] = {
            op_(SpvOpCompositeInsert, 6),
            m->v4t,
            np,
            nx2,
            lp,
            0u
        };
        sb_push_n(out, w, 6);
    }
    uint32_t final_pos = np;
    if (c->force_far_depth)
    {
        uint32_t w[] = {
            op_(SpvOpCompositeInsert, 6),
            m->v4t,
            np_far,
            pw,
            np,
            2u
        };
        sb_push_n(out, w, 6);
        final_pos = np_far;
        STEREO_LOG(
            "VS_FAR_DEPTH "
            "pos_in=%u "
            "pos_out=%u "
            "w=%u "
            "z_component=2",
            np,
            np_far,
            pw);
    }
    STEREO_LOG(
        "PROJ_WRITE pos_var=%u pptr=%u new_pos=%u x=%u view=%u pivot=1/conv",
        m->pos_var,
        pptr,
        final_pos,
        nx2,
        m->view_var);
    STEREO_LOG(
        "VIEWSPACE_PATCH "
        "mode=%d "
        "patching_outPos=%u "
        "projection_found=%u "
        "memberMask=0x%X",
        c->projection_mode,
        1,
        m->proj_found,
        c->dbg ? c->dbg->proj_member_mask : 0);
    {
        uint32_t w[] = {
            op_(SpvOpStore, 3),
            pptr,
            final_pos
        };
        sb_push_n(out, w, 3);
        STEREO_LOG(
            "VS_FINAL_STORE "
            "pptr=%u "
            "value=%u "
            "far=%u "
            "np=%u "
            "np_far=%u "
            "pw=%u",
            pptr,
            final_pos,
            c->force_far_depth,
            np,
            np_far,
            pw);
    }
}

static bool emit_mesh_position_adjust(
    SpvBuf *out,
    SpvMod *m,
    uint32_t *nid,
    uint32_t pos,
    uint32_t *new_pos,
    uint32_t cl,
    uint32_t cr,
    uint32_t cc,
    uint32_t cz,
    int projection_mode,
    bool have_view,
    uint32_t bt,
    float lo,
    float ro,
    float conv)
{
    uint32_t lv = 0;
    uint32_t isl = 0;
    uint32_t sel = 0;
    uint32_t px = (*nid)++;
    uint32_t nx = (*nid)++;
    uint32_t nx2 = (*nid)++;
    uint32_t np = (*nid)++;
    if (have_view)
    {
        lv = (*nid)++;
        isl = (*nid)++;
        sel = (*nid)++;
        {
            uint32_t w[] = {
                op_(SpvOpLoad, 4),
                m->it,
                lv,
                m->view_var
            };
            sb_push_n(out, w, 4);
        }
        {
            uint32_t w[] = {
                op_(SpvOpIEqual, 5),
                bt,
                isl,
                lv,
                cz
            };
            sb_push_n(out, w, 5);
        }
        {
            uint32_t w[] = {
                op_(SpvOpSelect, 6),
                m->ft,
                sel,
                isl,
                cr,
                cl
            };
            sb_push_n(out, w, 6);
        }
    }
    else
    {
        sel = cl;
    }
    {
        uint32_t w[] = {
            op_(SpvOpCompositeExtract, 5),
            m->ft,
            px,
            pos,
            0u
        };
        sb_push_n(out, w, 5);
    }
    //Off-axis projection
    uint32_t pw = (*nid)++;
    uint32_t convmag = (*nid)++;
    uint32_t tmp = (*nid)++;
    {
        uint32_t w[] = {
            op_(SpvOpCompositeExtract, 5),
            m->ft,
            pw,
            pos,
            3u
        };
        sb_push_n(out, w, 5);
    }
    {
        uint32_t w[] = {
            op_(SpvOpFMul, 5),
            m->ft,
            convmag,
            pw,
            cc
        };
        sb_push_n(out, w, 5);
    }
    {
        uint32_t w[] = {
            op_(SpvOpFMul, 5),
            m->ft,
            tmp,
            sel,
            convmag
        };
        sb_push_n(out, w, 5);
    }
    {
        uint32_t w[] = {
            op_(SpvOpFAdd, 5),
            m->ft,
            nx,
            px,
            sel
        };
        sb_push_n(out, w, 5);
    }
    {
        uint32_t w[] = {
            op_(SpvOpFSub, 5),
            m->ft,
            nx2,
            nx,
            tmp
        };
        sb_push_n(out, w, 5);
    }
    {
        uint32_t w[] = {
            op_(SpvOpCompositeInsert, 6),
            m->v4t,
            np,
            nx2,
            pos,
            0u
        };
        sb_push_n(out, w, 6);
    }
    *new_pos = np;
    return true;
}

static bool stereo_skip_shader_patch(uint64_t spv_hash)
{
    static bool skip_list_init;
    static bool skip_all;
    static char skip_list[1024];
    if (!skip_list_init)
    {
        const char *env =
        stereo_getenv("VKS3D_SKIP_SHADER_PATCHES");
        if (env)
        {
            strncpy(skip_list, env, sizeof(skip_list) - 1);
            skip_list[sizeof(skip_list) - 1] = '\0';
            skip_all = strchr(skip_list, '*') != NULL;
        }
        skip_list_init = true;
    }
    if (!skip_list[0])
        return false;
    if (skip_all)
    {
        STEREO_LOG(
            "SKIP_SHADER_PATCH hash=%016llx reason=wildcard",
            (unsigned long long)spv_hash);
        return true;
    }
    char hashstr[17];
    snprintf(
        hashstr,
        sizeof(hashstr),
        "%016llx",
        (unsigned long long)spv_hash);
    if (strstr(skip_list, hashstr))
    {
        STEREO_LOG(
            "SKIP_SHADER_PATCH hash=%s reason=hash",
            hashstr);
        return true;
    }
    return false;
}

static bool stereo_shader_is_disabled(uint64_t spv_hash)
{
    static bool disable_list_init;
    static bool disable_all;
    static char disable_list[1024];
    if (!disable_list_init)
    {
        const char *env = stereo_getenv("VKS3D_DISABLE_SHADER");
        if (env)
        {
            strncpy(disable_list, env, sizeof(disable_list) - 1);
            disable_list[sizeof(disable_list) - 1] = '\0';
            disable_all = strchr(disable_list, '*') != NULL;
        }
        disable_list_init = true;
    }
    if (!disable_list[0])
        return false;
    if (disable_all)
    {
        STEREO_LOG("SHADER_DISABLE_MATCH hash=%016llx reason=wildcard",(unsigned long long)spv_hash);
        return true;
    }
    char hashstr[17];
    snprintf(hashstr,sizeof(hashstr),"%016llx",(unsigned long long)spv_hash);
    if (strstr(disable_list, hashstr))
    {
        STEREO_LOG("SHADER_DISABLE_MATCH hash=%s reason=hash",hashstr);
        return true;
    }
    return false;
}

static bool stereo_disable_geometry_shader_spv(const uint32_t *in,size_t in_c,uint32_t **out,size_t *out_c,uint32_t *emit_count)
{
    if (!in || in_c < 5 || in[0] != SPIRV_MAGIC || !out || !out_c)
        return false;
    *out = NULL;
    *out_c = 0;
    if (emit_count)
        *emit_count = 0;
    uint32_t *copy = malloc(in_c * sizeof(uint32_t));
    if (!copy)
        return false;
    memcpy(copy,in,in_c * sizeof(uint32_t));
    bool is_geometry = false;
    uint32_t emits = 0;
    for (size_t i = 5; i < in_c;)
    {
        uint32_t op = copy[i] & 0xffffu;
        uint32_t wc = copy[i] >> 16;
        if (!wc || i + wc > in_c)
        {
            free(copy);
            return false;
        }
        if (op == SpvOpEntryPoint && wc >= 3 && copy[i + 1] == SpvExecGeometry)
            is_geometry = true;
        if (op == SpvOpEmitVertex || op == SpvOpEmitStreamVertex)
        {
            for (uint32_t j = 0; j < wc; j++)
                copy[i + j] = op_(0,1);
            emits++;
        }
        i += wc;
    }
    if (!is_geometry || !emits)
    {
        free(copy);
        return false;
    }
    *out = copy;
    *out_c = in_c;
    if (emit_count)
        *emit_count = emits;
    return true;
}

bool spirv_patch_stereo_mesh(
    const StereoConfig *cfg,
    const uint32_t *in,
    size_t in_c,
    uint32_t **out,
    size_t *out_c,
    float lo,
    float ro,
    float conv,
    bool inj_vi,
    StereoDebugCtx *dbg)
{
    if (!in || in_c < 5 || in[0] != SPIRV_MAGIC)
        return false;
    SpvMod m = {0};
    m.words = in;
    m.count = in_c;
    m.bound = m.words[3];
    m.value_capacity = m.bound + 128;
    m.value_from_matrix =
        calloc(m.value_capacity, sizeof(uint8_t));
    m.is_matrix_type =
        calloc(m.value_capacity, sizeof(uint8_t));
    m.is_matrix_ptr =
        calloc(m.value_capacity, sizeof(uint8_t));
    m.is_proj_value =
        calloc(m.value_capacity, sizeof(uint8_t));
    m.is_view_value =
        calloc(m.value_capacity, sizeof(uint8_t));
    if (!m.value_from_matrix ||
        !m.is_matrix_type ||
        !m.is_matrix_ptr ||
        !m.is_proj_value ||
        !m.is_view_value)
    {
        free_spv_provenance(&m);
        return false;
    }
    spv_scan(&m);
    STEREO_LOG(
        "MESH_OUTPUT_SCAN hash=%016llx pos_var=%u "
        "mesh_vertices_var=%u mesh_position_found=%u "
        "mesh_position_member=%u exec=%d",
        (unsigned long long)hash_spv(in, in_c),
        m.pos_var,
        m.mesh_vertices_var,
        m.mesh_position_found,
        m.mesh_position_member,
        m.exec_model);
    for (size_t di = 5; di < in_c;)
    {
        uint32_t dop = in[di] & 0xffff;
        uint32_t dwc = in[di] >> 16;
        if (!dwc || di + dwc > in_c)
            break;
        if (dop == SpvOpDecorate && dwc >= 4)
        {
            STEREO_LOG(
                "MESH_DECORATE id=%u decoration=%u extra=%u",
                in[di + 1],
                in[di + 2],
                dwc >= 4 ? in[di + 3] : 0);
            if (in[di + 2] == SpvDecorationBuiltIn)
            {
                STEREO_LOG(
                    "MESH_BUILTIN id=%u builtin=%u",
                    in[di + 1],
                    in[di + 3]);
            }
        }
        if (dop == SpvOpVariable && dwc >= 4)
        {
            STEREO_LOG(
                "MESH_VAR id=%u type=%u storage=%u",
                in[di + 2],
                in[di + 1],
                in[di + 3]);
        }
        else if (dop == SpvOpMemberDecorate && dwc >= 5)
        {
            STEREO_LOG(
                "MESH_MEMBER_DECORATE struct=%u member=%u decoration=%u extra=%u",
                in[di + 1],
                in[di + 2],
                in[di + 3],
                dwc >= 5 ? in[di + 4] : 0);
            if (in[di + 3] == SpvDecorationBuiltIn)
            {
                STEREO_LOG(
                    "MESH_MEMBER_BUILTIN struct=%u member=%u builtin=%u",
                    in[di + 1],
                    in[di + 2],
                    in[di + 4]);
            }
        }
        else if (dop == SpvOpTypeStruct && dwc >= 2)
        {
            STEREO_LOG(
                "MESH_STRUCT id=%u words=%u first_member=%u",
                in[di + 1],
                dwc,
                dwc >= 3 ? in[di + 2] : 0);
        }
        else if (dop == SpvOpAccessChain && dwc >= 5)
        {
            STEREO_LOG(
                "MESH_ACCESS_CHAIN result=%u ptr=%u base=%u index0=%u index1=%u",
                in[di + 2],
                in[di + 1],
                in[di + 3],
                in[di + 4],
                dwc >= 6 ? in[di + 5] : 0);
            if (m.exec_model == SpvExecMeshEXT &&
                m.mesh_vertices_var &&
                in[di + 3] == m.mesh_vertices_var)
            {
                uint32_t member_id = in[di + dwc - 1];
                uint32_t member_value = member_id;
                bool resolved =
                spv_resolve_u32_constant(
                    &m,
                    member_id,
                    &member_value);
                STEREO_LOG(
                    "MESH_CHAIN_MEMBER "
                    "result=%u "
                    "base=%u "
                    "member_id=%u "
                    "member_value=%u "
                    "resolved=%u "
                    "expected=%u",
                    in[di + 2],
                    in[di + 3],
                    member_id,
                    member_value,
                    resolved,
                    m.mesh_position_member);
            }
        }
        else if (dop == SpvOpStore && dwc >= 3)
        {
            STEREO_LOG(
                "MESH_STORE ptr=%u value=%u",
                in[di + 1],
                in[di + 2]);
        }
        di += dwc;
    }
    if (dbg)
    {
        dbg->has_matrix_ops = m.has_matrix_ops;
        dbg->direct_position_write =
            m.has_direct_position_write;
        dbg->has_proj_ubo = false;
        if (m.proj_found)
        {
            dbg->has_proj_ubo = true;
            dbg->proj_set = m.proj_set;
            dbg->proj_binding = m.proj_binding;
            dbg->proj_member_mask =
                m.proj_member_mask;
            dbg->proj_var = m.proj_var;
        }
    }
    STEREO_LOG(
        "MESH_SCAN hash=%016llx exec=%d patchable=%u pos=%u entry=%u matrix=%u direct=%u",
        (unsigned long long)hash_spv(in, in_c),
        m.exec_model,
        m.is_patchable,
        m.pos_var,
        m.entry_function,
        m.has_matrix_ops,
        m.has_direct_position_write);
    if (m.exec_model != SpvExecMeshEXT)
    {
        STEREO_LOG(
            "MESH_REJECT hash=%016llx reason=exec_model exec=%d expected=%d",
            (unsigned long long)hash_spv(in, in_c),
            m.exec_model,
            SpvExecMeshEXT);
        free_spv_provenance(&m);
        return false;
    }
    if (!m.mesh_vertices_var ||
        !m.mesh_position_found)
    {
        STEREO_LOG(
            "MESH_REJECT hash=%016llx reason=no_mesh_position "
            "vertices_var=%u position_found=%u member=%u",
            (unsigned long long)hash_spv(in, in_c),
            m.mesh_vertices_var,
            m.mesh_position_found,
            m.mesh_position_member);
        free_spv_provenance(&m);
        return false;
    }
    int projection_mode =
        cfg ? cfg->projection :
        STEREO_PROJECTION_PARALLEL;
    uint32_t nid = m.bound;
    uint32_t id_ptr_int = nid++;
    uint32_t id_new_it = 0;
    if (!m.it && inj_vi && !m.view_var)
    {
        id_new_it = nid++;
        m.it = id_new_it;
    }
    bool will_inj_vi =
        inj_vi &&
        !m.view_var &&
        m.it;
    uint32_t id_inj_view =
        will_inj_vi ? nid++ : 0;
    bool have_view =
        m.view_var ||
        will_inj_vi;
    uint32_t id_new_bt = 0;
    if (!m.bt &&
        !m.bt_type &&
        have_view &&
        m.it)
    {
        id_new_bt = nid++;
    }
    uint32_t id_cz = nid++;
    uint32_t id_cl = nid++;
    uint32_t id_cr = nid++;
    uint32_t id_cc = nid++;
    uint32_t uint_ptr =
        m.ptr_in_int ?
        m.ptr_in_int :
        id_ptr_int;
    uint32_t bt =
        m.bt ?
        m.bt :
        (m.bt_type ?
         m.bt_type :
         id_new_bt);
    SpvBuf ann;
    SpvBuf te;
    SpvBuf ob;
    if (!sb_init(&ann, 16) ||
        !sb_init(&te, 128) ||
        !sb_init(&ob, in_c + 256))
    {
        sb_free(&ann);
        sb_free(&te);
        sb_free(&ob);
        free_spv_provenance(&m);
        return false;
    }
    if (id_new_it)
    {
        uint32_t w[] = {
            op_(SpvOpTypeInt, 4),
            id_new_it,
            32,
            0
        };
        sb_push_n(&te, w, 4);
    }
    if (m.it && !m.ptr_in_int)
    {
        uint32_t w[] = {
            op_(SpvOpTypePointer, 4),
            id_ptr_int,
            SpvStorageInput,
            m.it
        };
        sb_push_n(&te, w, 4);
        m.ptr_in_int = id_ptr_int;
    }
    if (id_new_bt)
    {
        uint32_t w[] = {
            op_(SpvOpTypeBool, 2),
            id_new_bt
        };
        sb_push_n(&te, w, 2);
    }
    if (m.it)
    {
        uint32_t w[] = {
            op_(SpvOpConstant, 4),
            m.it,
            id_cz,
            0
        };
        sb_push_n(&te, w, 4);
    }
    {
        uint32_t w[] = {
            op_(SpvOpConstant, 4),
            m.ft,
            id_cl,
            0
        };
        memcpy(&w[3], &lo, sizeof(lo));
        sb_push_n(&te, w, 4);
    }
    {
        uint32_t w[] = {
            op_(SpvOpConstant, 4),
            m.ft,
            id_cr,
            0
        };
        memcpy(&w[3], &ro, sizeof(ro));
        sb_push_n(&te, w, 4);
    }
    {
        uint32_t w[] = {
            op_(SpvOpConstant, 4),
            m.ft,
            id_cc,
            0
        };
        memcpy(&w[3], &conv, sizeof(conv));
        sb_push_n(&te, w, 4);
    }
    if (will_inj_vi)
    {
        uint32_t d[] = {
            op_(SpvOpDecorate, 4),
            id_inj_view,
            SpvDecorationBuiltIn,
            SpvBuiltInViewIndex
        };
        sb_push_n(&ann, d, 4);
        uint32_t v[] = {
            op_(SpvOpVariable, 4),
            uint_ptr,
            id_inj_view,
            SpvStorageInput
        };
        sb_push_n(&te, v, 4);
        m.view_var = id_inj_view;
    }
    size_t ins_ann = 0;
    size_t ins_t = 0;
    bool in_entry_function = false;
    bool patched_position = false;
    for (size_t i = 5; i < in_c;)
    {
        uint32_t opx = in[i] & 0xffff;
        uint32_t wcx = in[i] >> 16;
        if (!wcx || i + wcx > in_c)
            break;
        if (!ins_ann &&
            (opx == SpvOpTypeVoid ||
             opx == SpvOpTypeBool ||
             opx == SpvOpTypeInt ||
             opx == SpvOpTypeFloat ||
             opx == SpvOpTypeVector ||
             opx == SpvOpTypeMatrix ||
             opx == SpvOpTypeImage ||
             opx == SpvOpTypeSampler ||
             opx == SpvOpTypeSampledImage ||
             opx == SpvOpTypeArray ||
             opx == SpvOpTypeRuntimeArray ||
             opx == SpvOpTypeStruct ||
             opx == SpvOpTypeOpaque ||
             opx == SpvOpTypePointer ||
             opx == SpvOpTypeFunction ||
             opx == SpvOpTypeForwardPointer ||
             opx == SpvOpConstantTrue ||
             opx == SpvOpConstantFalse ||
             opx == SpvOpConstant ||
             opx == SpvOpConstantComposite ||
             opx == SpvOpVariable))
        {
            ins_ann = i;
        }
        if (opx == SpvOpFunction)
        {
            in_entry_function =
                wcx >= 4 &&
                in[i + 2] == m.entry_function;
            if (in_entry_function)
                ins_t = i;
        }
        if (in_entry_function &&
            opx == SpvOpFunctionEnd)
        {
            break;
        }
        i += wcx;
    }
    if (!ins_t)
    {
        STEREO_LOG(
            "MESH_REJECT hash=%016llx reason=no_entry_function entry=%u",
            (unsigned long long)hash_spv(in, in_c),
            m.entry_function);
        sb_free(&ann);
        sb_free(&te);
        sb_free(&ob);
        free_spv_provenance(&m);
        return false;
    }
    STEREO_LOG(
        "MESH_ENTRY_FOUND hash=%016llx entry=%u ins_t=%zu",
        (unsigned long long)hash_spv(in, in_c),
        m.entry_function,
        ins_t);
    bool need_mv_cap =
        id_inj_view &&
        !m.has_mv_cap;
    bool mv_done = false;
    bool ann_done = false;
    bool te_done = false;
    bool ext_done = false;
    uint32_t spv_version = in[1];
    bool need_mv_ext =
        need_mv_cap &&
        ((spv_version >> 16) == 1) &&
        (((spv_version >> 8) & 0xff) == 0);
    sb_push_n(&ob, in, 5);
    for (size_t i = 5; i < in_c;)
    {
        if (!mv_done && need_mv_cap)
        {
            uint32_t c[] = {
                op_(SpvOpCapability, 2),
                SpvCapabilityMultiView
            };
            sb_push_n(&ob, c, 2);
            mv_done = true;
        }
        if (!ann_done && i == ins_ann)
        {
            sb_push_n(&ob, ann.w, ann.n);
            ann_done = true;
        }
        if (!te_done && i == ins_t)
        {
            sb_push_n(&ob, te.w, te.n);
            te_done = true;
        }
        uint32_t opx = in[i] & 0xffff;
        uint32_t wcx = in[i] >> 16;
        if (!wcx || i + wcx > in_c)
            break;
        if (!ext_done &&
            need_mv_ext &&
            opx != SpvOpCapability)
        {
            uint32_t e[] = {
                op_(SpvOpExtension, 6),
                0x5F565053,
                0x5F52484B,
                0x746C756D,
                0x65697669,
                0x00000077
            };
            sb_push_n(&ob, e, 6);
            ext_done = true;
        }
        if (id_inj_view &&
            opx == SpvOpEntryPoint &&
            wcx >= 4 &&
            in[i + 1] == SpvExecMeshEXT &&
            in[i + 2] == m.entry_function)
        {
            sb_push(
                &ob,
                ((wcx + 1) << 16) |
                SpvOpEntryPoint);
            sb_push_n(
                &ob,
                &in[i + 1],
                wcx - 1);
            sb_push(
                &ob,
                id_inj_view);
            i += wcx;
            continue;
        }
        if (in_entry_function &&
            opx == SpvOpStore &&
            wcx >= 3)
        {
            uint32_t ptr = in[i + 1];
            uint32_t value = in[i + 2];
            bool position_store = false;
            size_t scan = 5;
            while (scan < i)
            {
                uint32_t so = in[scan] & 0xffff;
                uint32_t sw = in[scan] >> 16;
                if (!sw || scan + sw > i)
                    break;
                if (so == SpvOpAccessChain && sw >= 5)
                {
                    if (m.exec_model == SpvExecMeshEXT)
                    {
                        if (m.mesh_vertices_var &&
                            m.mesh_position_found &&
                            sw >= 5 &&
                            in[scan + 2] == ptr &&
                            in[scan + 3] == m.mesh_vertices_var)
                        {
                            uint32_t member_id = in[scan + sw - 1];
                            uint32_t member_value = member_id;
                            if (spv_resolve_u32_constant(
                                &m,
                                member_id,
                                &member_value) &&
                                member_value == m.mesh_position_member)
                            {
                                position_store = true;
                                STEREO_LOG(
                                    "MESH_POSITION_STORE_MATCH "
                                    "store_ptr=%u "
                                    "chain_result=%u "
                                    "base=%u "
                                    "member_id=%u "
                                    "member=%u "
                                    "words=%u",
                                    ptr,
                                    in[scan + 2],
                                    in[scan + 3],
                                    member_id,
                                    member_value,
                                    sw);
                            }
                        }
                    }
                    else if (in[scan + 3] == m.pos_var &&
                        in[scan + sw - 1] == 0)
                    {
                        position_store = true;
                    }
                }
                scan += sw;
            }
            if (position_store)
            {
                STEREO_LOG(
                    "MESH_POSITION_PATCH "
                    "ptr=%u "
                    "value=%u "
                    "viewVar=%u "
                    "haveView=%u "
                    "projection=%d",
                    ptr,
                    value,
                    m.view_var,
                    have_view,
                    projection_mode);
                uint32_t np = 0;
                emit_mesh_position_adjust(
                    &ob,
                    &m,
                    &nid,
                    value,
                    &np,
                    id_cl,
                    id_cr,
                    id_cc,
                    id_cz,
                    projection_mode,
                    have_view,
                    bt,
                    lo,
                    ro,
                    conv);
                uint32_t w[] = {
                    op_(SpvOpStore, 3),
                    ptr,
                    np
                };
                sb_push_n(&ob, w, 3);
                patched_position = true;
                i += wcx;
                continue;
            }
        }
        sb_push_n(&ob, &in[i], wcx);
        i += wcx;
    }
    if (!ext_done && need_mv_ext)
    {
        uint32_t e[] = {
            op_(SpvOpExtension, 6),
            0x5F565053,
            0x5F52484B,
            0x746C756D,
            0x65697669,
            0x00000077
        };
        sb_push_n(&ob, e, 6);
    }
    if (!ann_done)
        sb_push_n(&ob, ann.w, ann.n);
    if (!te_done)
        sb_push_n(&ob, te.w, te.n);
    if (!patched_position)
    {
        STEREO_LOG(
            "MESH_REJECT hash=%016llx reason=no_position_store pos_var=%u entry=%u",
            (unsigned long long)hash_spv(in, in_c),
            m.pos_var,
            m.entry_function);
        sb_free(&ann);
        sb_free(&te);
        sb_free(&ob);
        free_spv_provenance(&m);
        return false;
    }
    STEREO_LOG(
        "MESH_PATCH_RESULT hash=%016llx patched_position=%u",
        (unsigned long long)hash_spv(in, in_c),
        patched_position);
    STEREO_LOG(
        "MESH_PATCH hash=%016llx words=%zu pos=%u view=%u matrix=%u",
        (unsigned long long)hash_spv(in, in_c),
        in_c,
        m.pos_var,
        m.view_var,
        m.has_matrix_ops);
    ob.w[3] = nid;
    *out = ob.w;
    *out_c = ob.n;
    sb_free(&ann);
    sb_free(&te);
    free_spv_provenance(&m);
    return true;
}

static bool spv_vs_uniform_fma_position_signature(const uint32_t *w,size_t count)
{
    uint32_t extinst_count=0;
    uint32_t fmul_count=0;
    uint32_t shuffle_count=0;
    uint32_t shuffle_mask=0;
    uint32_t shuffle_source=0;
    uint32_t composite_count=0;
    uint32_t bitcast_count=0;
    for(size_t i=5;i<count;)
    {
        uint32_t wc=w[i]>>16;
        uint32_t op=w[i]&0xffff;
        if(!wc||i+wc>count)
            break;
        if(op==SpvOpExtInst)
            extinst_count++;
        else if(op==SpvOpFMul)
            fmul_count++;
        else if(op==SpvOpVectorShuffle&&wc>=9)
        {
            uint32_t source=w[i+3];
            uint32_t component=w[i+5];
            if(source!=w[i+4]||component>3||w[i+6]!=component||w[i+7]!=component||w[i+8]!=component)
                return false;
            if(shuffle_source&&shuffle_source!=source)
                return false;
            shuffle_source=source;
            shuffle_mask|=1u<<component;
            shuffle_count++;
        }
        else if(op==SpvOpCompositeConstruct)
            composite_count++;
        else if(op==SpvOpBitcast)
            bitcast_count++;
        i+=wc;
    }
    return extinst_count==3&&fmul_count==1&&shuffle_count==4&&shuffle_mask==0xF&&composite_count==4&&bitcast_count==4;
}

static bool
spv_has_six_float_clip_distance_output(const uint32_t *words, size_t count)
{
    if (!words || count < 5)
        return false;
    uint32_t clip_var = 0;
    for (size_t i = 5; i < count; )
    {
        uint32_t op = words[i] & 0xffffu;
        uint32_t wc = words[i] >> 16;
        if (!wc || i + wc > count)
            break;
        if (op == SpvOpDecorate && wc >= 4 &&
            words[i + 2] == SpvDecorationBuiltIn &&
            words[i + 3] == SpvBuiltInClipDistance)
        {
            clip_var = words[i + 1];
            break;
        }
        i += wc;
    }
    if (!clip_var)
        return false;
    uint32_t pointer_type = 0;
    for (size_t i = 5; i < count; )
    {
        uint32_t op = words[i] & 0xffffu;
        uint32_t wc = words[i] >> 16;
        if (!wc || i + wc > count)
            break;
        if (op == SpvOpVariable && wc >= 4 &&
            words[i + 2] == clip_var &&
            words[i + 3] == SpvStorageClassOutput)
        {
            pointer_type = words[i + 1];
            break;
        }
        i += wc;
    }
    if (!pointer_type)
        return false;
    uint32_t array_type = 0;
    for (size_t i = 5; i < count; )
    {
        uint32_t op = words[i] & 0xffffu;
        uint32_t wc = words[i] >> 16;
        if (!wc || i + wc > count)
            break;
        if (op == SpvOpTypePointer && wc >= 4 &&
            words[i + 1] == pointer_type &&
            words[i + 2] == SpvStorageClassOutput)
        {
            array_type = words[i + 3];
            break;
        }
        i += wc;
    }
    if (!array_type)
        return false;
    uint32_t element_type = 0;
    uint32_t length_id = 0;
    for (size_t i = 5; i < count; )
    {
        uint32_t op = words[i] & 0xffffu;
        uint32_t wc = words[i] >> 16;
        if (!wc || i + wc > count)
            break;
        if (op == SpvOpTypeArray && wc >= 4 &&
            words[i + 1] == array_type)
        {
            element_type = words[i + 2];
            length_id = words[i + 3];
            break;
        }
        i += wc;
    }
    if (!element_type || !length_id)
        return false;
    bool float32 = false;
    uint32_t array_length = 0;
    for (size_t i = 5; i < count; )
    {
        uint32_t op = words[i] & 0xffffu;
        uint32_t wc = words[i] >> 16;
        if (!wc || i + wc > count)
            break;
        if (op == SpvOpTypeFloat && wc >= 3 &&
            words[i + 1] == element_type &&
            words[i + 2] == 32)
            float32 = true;
        if (op == SpvOpConstant && wc >= 4 &&
            words[i + 2] == length_id)
            array_length = words[i + 3];
        i += wc;
    }
    return float32 && array_length == 6;
}

/* ── Public patcher ──────────────────────────────────────────────────────── */
bool spirv_patch_stereo_vertex(
    const StereoConfig *cfg,
    const uint32_t *in,
    size_t in_c,
    uint32_t **out,
    size_t *out_c,
    float lo,
    float ro,
    float conv,
    bool inj_vi,
    bool force_far_depth,
    bool procedural_sky,
    StereoDebugCtx *dbg)
{
    STEREO_LOG("CALLED spirv_patch_stereo_vertex");
    if (!in || in_c < 5 || in[0] != SPIRV_MAGIC)
        return false;
    int projection_mode =
        cfg ? cfg->projection : STEREO_PROJECTION_PARALLEL;
    SpvMod m = {0};
    m.words = in;
    m.count = in_c;
    m.bound = m.words[3];
    m.value_capacity = m.bound + 64;
    m.value_from_matrix =
        calloc(m.value_capacity, sizeof(uint8_t));
    m.is_matrix_type =
        calloc(m.value_capacity, sizeof(uint8_t));
    m.is_matrix_ptr =
        calloc(m.value_capacity, sizeof(uint8_t));
    m.is_proj_value =
        calloc(m.value_capacity, sizeof(uint8_t));
    m.is_view_value =
        calloc(m.value_capacity, sizeof(uint8_t));
    if (!m.value_from_matrix ||
        !m.is_matrix_type ||
        !m.is_matrix_ptr ||
        !m.is_proj_value ||
        !m.is_view_value)
    {
        free_spv_provenance(&m);
        return false;
    }
    /* Analyze shader structure before modification:
     * - matrix provenance
     * - gl_Position location
     * - ViewIndex availability
     * - entry point classification
     */
    spv_scan(&m);
    bool mono_shadow_cfg = cfg && cfg->mono_shadow;
    bool mono_shadow_dbg = dbg != NULL;
    bool mono_shadow_stage = mono_shadow_dbg && dbg->stage == (uint32_t)VK_SHADER_STAGE_VERTEX_BIT;
    bool mono_shadow_multiview = mono_shadow_dbg && dbg->is_multiview;
    bool mono_shadow_dynamic = mono_shadow_dbg && dbg->has_dynamic_rendering;
    bool mono_shadow_color_count = mono_shadow_dbg && dbg->color_attachment_count == 1;
    bool mono_shadow_color_format = mono_shadow_dbg && dbg->color_attachment0_format != VK_FORMAT_UNDEFINED;
    bool mono_shadow_depth_format = mono_shadow_dbg && dbg->depth_attachment_format == VK_FORMAT_UNDEFINED;
    bool mono_shadow_depth_test = mono_shadow_dbg && !dbg->depth_test_enable;
    bool mono_shadow_depth_write = mono_shadow_dbg && !dbg->depth_write_enable;
    bool mono_shadow_exec_model = m.exec_model == SpvExecVertex;
    bool mono_shadow_position = m.pos_var != 0;
    bool mono_shadow_clip_distance = spv_has_six_float_clip_distance_output(m.words, m.count);
    bool mono_shadow_clip_candidate =
        mono_shadow_cfg &&
        mono_shadow_dbg &&
        mono_shadow_stage &&
        mono_shadow_multiview &&
        mono_shadow_dynamic &&
        mono_shadow_color_count &&
        mono_shadow_color_format &&
        mono_shadow_depth_format &&
        mono_shadow_depth_test &&
        mono_shadow_depth_write &&
        mono_shadow_exec_model &&
        mono_shadow_position &&
        mono_shadow_clip_distance;
    STEREO_LOG(
        "MONO_SHADOW_CLIP_DISTANCE_SKIP pipeline=%u candidate=%u cfg=%u dbg=%u stage=%u multiview=%u dynamic=%u color_count=%u color_format=%u depth_format=%u depth_test_disabled=%u depth_write_disabled=%u exec_model=%u position=%u clip_distance=%u actual_stage=%u actual_exec=%d actual_pos=%u actual_view=%u actual_dynamic=%u actual_colors=%u actual_color0=%u actual_depth=%u actual_depth_test=%u actual_depth_write=%u",
        mono_shadow_dbg ? dbg->pipeline_index : UINT32_MAX,
        mono_shadow_clip_candidate,
        mono_shadow_cfg,
        mono_shadow_dbg,
        mono_shadow_stage,
        mono_shadow_multiview,
        mono_shadow_dynamic,
        mono_shadow_color_count,
        mono_shadow_color_format,
        mono_shadow_depth_format,
        mono_shadow_depth_test,
        mono_shadow_depth_write,
        mono_shadow_exec_model,
        mono_shadow_position,
        mono_shadow_clip_distance,
        mono_shadow_dbg ? dbg->stage : UINT32_MAX,
        m.exec_model,
        m.pos_var,
        mono_shadow_dbg ? dbg->is_multiview : 0,
        mono_shadow_dbg ? dbg->has_dynamic_rendering : 0,
        mono_shadow_dbg ? dbg->color_attachment_count : 0,
        mono_shadow_dbg ? dbg->color_attachment0_format : 0,
        mono_shadow_dbg ? dbg->depth_attachment_format : 0,
        mono_shadow_dbg ? dbg->depth_test_enable : 0,
        mono_shadow_dbg ? dbg->depth_write_enable : 0);
    if (mono_shadow_clip_candidate)
    {
        free_spv_provenance(&m);
        return false;
    }
    STEREO_LOG(
        "VS_SCAN bound=%u it=%u ptr_in_int=%u view=%u",
        m.bound,
        m.it,
        m.ptr_in_int,
        m.view_var);
    /*
     * Optional shader blacklist.
     * Used for debugging shaders that should remain untouched.
     */
    uint64_t spv_hash = hash_spv(m.words, m.count);

    //if (m.proj_found && m.proj_member_mask == 0x5)
    //{
    //    projection_mode = STEREO_PROJECTION_OFF_AXIS;
    //    STEREO_LOG(
    //        "PROJ_FIXUP forcing off-axis projection hash=%016llx mask=0x%X",
    //        (unsigned long long)spv_hash,
    //        m.proj_member_mask);
    //}

    /* Reject trivial passthrough vertex shaders.
     * World geometry always contains matrix math.
     * Fullscreen/UI shaders generally don't.
     */
    //if (m.exec_model == SpvExecVertex)
    //{
    //    if (!m.has_matrix_ops)
    //    {
    //        STEREO_LOG(
    //            "PATCH_SKIP no_matrix hash=%016llx exec=%u dots=%u direct=%u emit=%u pos=%u block=%u",
    //            (unsigned long long)spv_hash,
    //            m.exec_model,
    //            m.dot_count,
    //            m.has_direct_position_write,
    //            m.emit_count,
    //            m.pos_var,
    //            m.pos_is_block);
    //        free_spv_provenance(&m);
    //        return false;
    //    }
    //}
    STEREO_LOG("VS_CLASSIFY hash=%016llx matrix=%u direct_pos=%u v2_pos=%u loc0_count=%u screen_count=%u zw=%u dot=%u emit=%u viewindex=%u pos=%u block=%u",
        (unsigned long long)spv_hash,m.has_matrix_ops,m.has_direct_position_write,m.has_v2_position_input, m.location0_count,m.screen_value_count ,m.screen_has_zw_use,m.dot_count,m.emit_count,m.has_viewindex_builtin,m.pos_var,m.pos_is_block);

    if(stereo_skip_shader_patch(spv_hash))
    {
        free_spv_provenance(&m);
        return false;
    }
    if(cfg&&cfg->mono_shadow&&m.exec_model==SpvExecVertex&&m.has_direct_position_write&&m.has_vertex_attr&&m.has_buffer_var&&!m.has_matrix_ops&&!m.has_vector_matrix_ops&&m.dot_count==0&&spv_vs_uniform_fma_position_signature(m.words,m.count))
    {
        STEREO_LOG("MONO_SHADOW_VS_SKIP hash=%016llx reason=uniform_fma_position_signature",(unsigned long long)spv_hash);
        free_spv_provenance(&m);
        return false;
    }
    /*
     * Reject known monoscopic screen-space/UI shaders.
     *
     * A direct position write alone is not sufficient to classify
     * a vertex shader as UI: some geometry shaders also write
     * positions directly without recognizable matrix operations.
     * Use the quad/vertex-binding test together with the direct
     * position test to identify screen-space shaders.
     */
    if(cfg&&cfg->mono_ui)
    {
        bool ui_candidate=(m.exec_model==SpvExecVertex&&m.pos_is_block&&!m.has_matrix_ops&&!m.has_vector_matrix_ops&&m.has_v2_position_input&&m.dot_count<=2&&!m.screen_has_zw_use&&!m.has_emit_vertex&&m.screen_value_count<=4)||(m.exec_model==SpvExecVertex&&m.location0_count>0&&m.screen_value_count>0&&!m.screen_has_zw_use&&!m.has_emit_vertex&&m.has_direct_position_write)||(m.exec_model==SpvExecVertex&&m.proj_found&&m.dot_count==2&&m.location0_count>0&&m.screen_value_count>0&&!m.has_emit_vertex&&!m.has_matrix_ops&&!m.has_vector_matrix_ops)||(m.exec_model==SpvExecVertex&&m.proj_found&&m.dot_count==2&&m.location0_count>0&&m.screen_value_count>0&&m.screen_has_zw_use&&!m.has_emit_vertex&&m.has_matrix_ops)||spv_vs_unprojected_attr_only(&m);
        if(ui_candidate)
        {
            STEREO_LOG("VERTEX_UI_SKIP hash=%016llx exec=%u pos=%u block=%u v2pos=%u loc0_count=%u screen_count=%u zw=%u matrix=%u vmatrix=%u direct=%u emit=%u proj=%u dots=%u gs_in=%u gs_out=%u gs_vertices=%u",(unsigned long long)spv_hash,m.exec_model,m.pos_var,m.pos_is_block,m.has_v2_position_input,m.location0_count,m.screen_value_count,m.screen_has_zw_use,m.has_matrix_ops,m.has_vector_matrix_ops,m.has_direct_position_write,m.emit_count,m.proj_found,m.dot_count,m.geometry_input_mode,m.geometry_output_mode,m.geometry_output_vertices);
            free_spv_provenance(&m);
            return false;
        }
    }
    if (dbg && !dbg->is_multiview)
    {
        STEREO_LOG(
            "PATCH_SKIP non-multiview render pass");
        free_spv_provenance(&m);
        return false;
    }
    STEREO_LOG(
        "PATCH_ANALYSIS hash=%016llx exec=%u patchable=%d pos=%u block=%d member=%u view=%u matrix=%d direct=%d v2pos=%d dots=%u emit=%u mv=%d",
        (unsigned long long)spv_hash,
        m.exec_model,
        m.is_patchable,
        m.pos_var,
        m.pos_is_block,
        m.pos_member_idx,
        m.view_var,
        m.has_matrix_ops,
        m.has_direct_position_write,
        m.has_v2_position_input,
        m.dot_count,
        m.emit_count,
        m.has_viewindex_builtin);
    STEREO_LOG(
        "PROJ_FINAL hash=%016llx exec=%u found=%u set=%u binding=%u mask=0x%X access=%u loads=%u mtv=%u",
        (unsigned long long)spv_hash,
        m.exec_model,
        m.proj_found,
        m.proj_set,
        m.proj_binding,
        m.proj_member_mask,
        m.proj_access_count,
        m.proj_load_count,
        m.proj_mtv_count);
    STEREO_LOG(
        "PROJ_DESCRIPTOR hash=%016llx struct=%u ptr=%u var=%u set=%u binding=%u",
        (unsigned long long)spv_hash,
        m.proj_struct_type,
        m.proj_ptr_type,
        m.proj_var,
        m.proj_set,
        m.proj_binding);
    if (m.proj_found)
    {
        STEREO_LOG(
            "PROJ_UBO hash=%016llx set=%u binding=%u mask=0x%X var=%u",
            (unsigned long long)spv_hash,
            m.proj_set,
            m.proj_binding,
            m.proj_member_mask,
            m.proj_var);
    }
    if (dbg)
    {
        dbg->has_matrix_ops = m.has_matrix_ops;
        dbg->direct_position_write = m.has_direct_position_write;
        dbg->has_proj_ubo = false;
        if (m.proj_found)
        {
            dbg->has_proj_ubo = true;
            dbg->proj_set = m.proj_set;
            dbg->proj_binding = m.proj_binding;
            dbg->proj_member_mask = m.proj_member_mask;
            dbg->proj_var = m.proj_var;
        }
        STEREO_LOG(
            "PROJ_DETECT hash=%016llx found=%u set=%u binding=%u mask=0x%X var=%u",
            (unsigned long long)spv_hash,
            m.proj_found,
            dbg->proj_set,
            dbg->proj_binding,
            dbg->proj_member_mask,
            dbg->proj_var);
        STEREO_LOG(
            "PROJ_TRACE access_count=%u load_count=%u mtv_count=%u mask=0x%X",
            m.proj_access_count,
            m.proj_load_count,
            m.proj_mtv_count,
            m.proj_member_mask);
    }
    if (m.exec_model == SpvExecVertex)
    {
        if (!m.pos_var)
        {
            STEREO_LOG(
                "PATCH_SKIP no gl_Position hash=%016llx exec=%u",
                (unsigned long long)spv_hash,
                (unsigned)m.exec_model);
            free_spv_provenance(&m);
            return false;
        }
    }
    if (!m.is_patchable)
    {
        STEREO_LOG(
            "PATCH_SKIP not_patchable hash=%016llx exec=%u pos=%u matrix=%d direct=%d v2pos=%d",
            (unsigned long long)spv_hash,
            (unsigned)m.exec_model,
            m.pos_var,
            m.has_matrix_ops,
            m.has_direct_position_write,
            m.has_v2_position_input);
        free_spv_provenance(&m);
        return false;
    }
    /* Allocate new SPIR-V IDs and prepare injected objects:
     * - output position pointer
     * - ViewIndex input
     * - stereo constants
     * - temporary types
     *
     * Future projection-matrix patching should extend this stage.
     */
    bool is_gs =
        (m.exec_model == SpvExecGeometry);
    if (is_gs)
    {
        STEREO_LOG(
            "GS_PATCH hash=%016llx words=%zu pos=%u block=%d emit=%d matrix=%d view=%u",
            (unsigned long long)spv_hash,
            m.count,
            m.pos_var,
            m.pos_is_block,
            m.has_emit_vertex,
            m.has_matrix_ops,
            m.view_var);
    }
    uint32_t nid = m.bound;
    uint32_t id_ptr_v4 = nid++;
    uint32_t id_ptr_int = nid++;
    uint32_t id_new_it = 0;
    if (!m.it && inj_vi && !m.view_var)
    {
        id_new_it = nid++;
        m.it = id_new_it;
    }
    bool will_inj_vi =
        inj_vi &&
        !m.view_var &&
        m.it;
    uint32_t id_inj_view =
        will_inj_vi ? nid++ : 0;
    bool have_view =
        m.view_var ||
        will_inj_vi;
    uint32_t id_new_bt = 0;
    if (!m.bt &&
        !m.bt_type &&
        have_view &&
        m.it)
    {
        id_new_bt = nid++;
    }
    uint32_t bt_for_types =
    m.bt ?
    m.bt :
    (m.bt_type ? m.bt_type : id_new_bt);
    uint32_t id_v4bt = 0;
    bool new_v4bt = false;
    if (bt_for_types)
        id_v4bt = spirv_find_vector_type(in,in_c,bt_for_types,4);
    if (!id_v4bt && m.v4t && bt_for_types)
    {
        id_v4bt = nid++;
        new_v4bt = true;
    }
    uint32_t id_cz = nid++;
    uint32_t id_cf0 = nid++;
    uint32_t id_cf1 = nid++;
    uint32_t id_cl = nid++;
    uint32_t id_cr = nid++;
    uint32_t id_cc = nid++;
    uint32_t id_bg_expand = nid++;
    /* ---- dynamic stereo values through buffer device address ---- */
    bool     dyn_on = cfg && cfg->dyn_addr && m.v4t && m.ft;
    uint32_t dyn_ut = 0, dyn_v2 = 0, dyn_ptr = 0, dyn_ac0 = 0, dyn_ac1 = 0;
    uint32_t dyn_c[4] = { 0, 0, 0, 0 };
    bool     dyn_new_ut = false, dyn_new_v2 = false, dyn_new_ptr = false;
    bool     dyn_need_cap = false, dyn_need_ext = false, dyn_patch_model = false;
    if (dyn_on)
    {
        uint32_t am = spirv_addressing_model(in, in_c);
        if (am != SpvAddressingModelLogical &&
            am != SpvAddressingModelPhysicalStorageBuffer64)
            dyn_on = false; /* unusual addressing model: keep baked constants */
    }
    if (dyn_on)
    {
        dyn_ut = m.ut;
        if (!dyn_ut) { dyn_ut = nid++; dyn_new_ut = true; }
        dyn_v2 = dyn_new_ut ? 0 : spirv_find_vector_type(in, in_c, dyn_ut, 2);
        if (!dyn_v2) { dyn_v2 = nid++; dyn_new_v2 = true; }
        dyn_ptr = spirv_find_psb_ptr(in, in_c, m.v4t);
        if (!dyn_ptr) { dyn_ptr = nid++; dyn_new_ptr = true; }
        for (int k = 0; k < 4; k++) dyn_c[k] = nid++;
        dyn_ac0 = nid++;
        dyn_ac1 = nid++;
        dyn_need_cap = !spirv_has_capability(in, in_c, SpvCapabilityPhysicalStorageBufferAddresses);
        dyn_need_ext = dyn_need_cap && in[1] < 0x00010500u;
        dyn_patch_model = (spirv_addressing_model(in, in_c) == SpvAddressingModelLogical);
    }
    STEREO_LOG(
        "VS_NEW_IDS "
        "bound=%u "
        "next=%u "
        "ptr_v4=%u "
        "ptr_int=%u "
        "new_it=%u "
        "inj_view=%u "
        "new_bool=%u "
        "bg_expand=%u "
        "cz=%u "
        "cf0=%u "
        "cf1=%u "
        "cl=%u "
        "cr=%u "
        "cc=%u",
        m.bound,
        nid,
        id_ptr_v4,
        id_ptr_int,
        id_new_it,
        id_inj_view,
        id_new_bt,
        id_bg_expand,
        id_cz,
        id_cf0,
        id_cf1,
        id_cl,
        id_cr,
        id_cc);
    uint32_t uv4 =
        m.ptr_out_v4 ?
        m.ptr_out_v4 :
        id_ptr_v4;
    uint32_t uint_ =
        m.ptr_in_int ?
        m.ptr_in_int :
        id_ptr_int;
    uint32_t bt =
        m.bt ?
        m.bt :
        (m.bt_type ? m.bt_type : id_new_bt);
    /* Additional SPIR-V declarations inserted before the entry function:
     * - new types
     * - constants
     * - ViewIndex variable
     */
    SpvBuf ann;
    SpvBuf te;
    if (!sb_init(&ann, 16) || !sb_init(&te, 96))
    {
        free_spv_provenance(&m);
        return false;
    }
    if (id_new_it)
    {
        uint32_t w[] =
        {
            op_(SpvOpTypeInt, 4),
            id_new_it,
            32,
            1
        };
        sb_push_n(&te, w, 4);
    }
    if (!m.ptr_out_v4)
    {
        uint32_t w[] =
        {
            op_(SpvOpTypePointer, 4),
            id_ptr_v4,
            SpvStorageOutput,
            m.v4t
        };
        sb_push_n(&te, w, 4);
    }
    if (m.it && !m.ptr_in_int)
    {
        uint32_t w[] =
        {
            op_(SpvOpTypePointer, 4),
            id_ptr_int,
            SpvStorageInput,
            m.it
        };
        sb_push_n(&te, w, 4);
        m.ptr_in_int = id_ptr_int;
        uint_ = id_ptr_int;
    }
    if (id_new_bt)
    {
        uint32_t w[] =
        {
            op_(SpvOpTypeBool, 2),
            id_new_bt
        };
        sb_push_n(&te, w, 2);
    }
    if (new_v4bt)
    {
        uint32_t w[] =
        {
            op_(SpvOpTypeVector, 4),
            id_v4bt,
            bt_for_types,
            4
        };
        sb_push_n(&te, w, 4);
    }
    if (m.it)
    {
        uint32_t w[] =
        {
            op_(SpvOpConstant, 4),
            m.it,
            id_cz,
            0
        };
        sb_push_n(&te, w, 4);
    }
    {
        uint32_t w[4] =
        {
            op_(SpvOpConstant, 4),
            m.ft,
            id_cf0,
            0
        };
        float z = 0.0f;
        memcpy(&w[3], &z, sizeof(z));
        sb_push_n(&te, w, 4);
    }
    {
        uint32_t w[4] =
        {
            op_(SpvOpConstant, 4),
            m.ft,
            id_cf1,
            0
        };
        float one = 1.0f;
        memcpy(&w[3], &one, sizeof(one));
        sb_push_n(&te, w, 4);
    }
    {
        uint32_t w[4] =
        {
            op_(SpvOpConstant, 4),
            m.ft,
            id_cl,
            0
        };
        memcpy(&w[3], &lo, sizeof(lo));
        sb_push_n(&te, w, 4);
    }
    {
        uint32_t w[4] =
        {
            op_(SpvOpConstant, 4),
            m.ft,
            id_cr,
            0
        };
        memcpy(&w[3], &ro, sizeof(ro));
        sb_push_n(&te, w, 4);
    }
    {
        uint32_t w[4] =
        {
            op_(SpvOpConstant, 4),
            m.ft,
            id_cc,
            0
        };
        memcpy(&w[3], &conv, sizeof(conv));
        sb_push_n(&te, w, 4);
    }
    {
        uint32_t w[4] =
        {
            op_(SpvOpConstant, 4),
            m.ft,
            id_bg_expand,
            0
        };
        float bg_expand = fmaxf(fabsf(lo * conv), fabsf(ro * conv));
        memcpy(&w[3], &bg_expand, sizeof(bg_expand));
        sb_push_n(&te, w, 4);
    }
    STEREO_LOG(
        "VS_OFFSETS "
        "hash=%016llx "
        "lo=%+.9f "
        "ro=%+.9f "
        "conv=%+.9f "
        "cl=%u "
        "cr=%u "
        "cc=%u",
        (unsigned long long)spv_hash,
        lo,
        ro,
        conv,
        id_cl,
        id_cr,
        id_cc);
    if (will_inj_vi)
    {
        uint32_t d[] =
        {
            op_(SpvOpDecorate, 4),
            id_inj_view,
            SpvDecorationBuiltIn,
            SpvBuiltInViewIndex
        };
        sb_push_n(&ann, d, 4);
        uint32_t v[] =
        {
            op_(SpvOpVariable, 4),
            uint_,
            id_inj_view,
            SpvStorageInput
        };
        sb_push_n(&te, v, 4);
        m.view_var = id_inj_view;
    }
    if (dyn_on)
    {
        if (dyn_new_ut)
        {
            uint32_t w[] = { op_(SpvOpTypeInt, 4), dyn_ut, 32, 0 };
            sb_push_n(&te, w, 4);
        }
        if (dyn_new_v2)
        {
            uint32_t w[] = { op_(SpvOpTypeVector, 4), dyn_v2, dyn_ut, 2 };
            sb_push_n(&te, w, 4);
        }
        if (dyn_new_ptr)
        {
            uint32_t w[] = { op_(SpvOpTypePointer, 4), dyn_ptr, SpvStorageClassPhysicalStorageBuffer, m.v4t };
            sb_push_n(&te, w, 4);
        }
        uint64_t a0 = cfg->dyn_addr;
        uint64_t a1 = a0 + 16u;
        uint32_t lohi[4] = { (uint32_t)(a0 & 0xffffffffu), (uint32_t)(a0 >> 32),
                             (uint32_t)(a1 & 0xffffffffu), (uint32_t)(a1 >> 32) };
        for (int k = 0; k < 4; k++)
        {
            uint32_t w[] = { op_(SpvOpConstant, 4), dyn_ut, dyn_c[k], lohi[k] };
            sb_push_n(&te, w, 4);
        }
        {
            uint32_t w[] = { op_(SpvOpConstantComposite, 5), dyn_v2, dyn_ac0, dyn_c[0], dyn_c[1] };
            sb_push_n(&te, w, 5);
        }
        {
            uint32_t w[] = { op_(SpvOpConstantComposite, 5), dyn_v2, dyn_ac1, dyn_c[2], dyn_c[3] };
            sb_push_n(&te, w, 5);
        }
        STEREO_LOG(
            "VS_DYN_STEREO hash=%016llx addr=0x%llx cap=%u ext=%u model=%u new_ut=%u new_v2=%u new_ptr=%u",
            (unsigned long long)spv_hash,
            (unsigned long long)a0,
            (unsigned)dyn_need_cap,
            (unsigned)dyn_need_ext,
            (unsigned)dyn_patch_model,
            (unsigned)dyn_new_ut,
            (unsigned)dyn_new_v2,
            (unsigned)dyn_new_ptr);
    }
    BodyCtx bc =
    {
        .m                   = &m,
        .have_view           = have_view,
        .has_projection_path = false,
        .has_view_path       = false,
        .uv4                 = uv4,
        .uint_               = uint_,
        .bt                  = bt,
        .cz                  = id_cz,
        .cf0                 = id_cf0,
        .cf1                 = id_cf1,
        .cl                  = id_cl,
        .cr                  = id_cr,
        .cc                  = id_cc,
        .projection_mode     = projection_mode,
        .force_far_depth     = force_far_depth,
        .procedural_sky      = procedural_sky,
        .bg_expand           = id_bg_expand,
        .lo_dbg              = lo,
        .ro_dbg              = ro,
        .dyn_ptr_t           = dyn_on ? dyn_ptr : 0,
        .dyn_addr_c0         = dyn_ac0,
        .dyn_addr_c1         = dyn_ac1,
        .dbg                 = dbg
    };
    /* Vertex/TessEval shaders:
     * inject after final position calculation.
     *
     * Geometry shaders:
     * inject before EmitVertex.
     */
    size_t ins_ann = 0;
    size_t ins_t = 0;
    size_t ins_b = 0;
    bool in_entry_function = false;
    for (size_t i = 5; i < in_c;)
    {
        uint32_t opx = in[i] & 0xffff;
        uint32_t wcx = in[i] >> 16;
        if (!wcx || i + wcx > in_c)
            break;
        if (opx == SpvOpVariable && wcx >= 4)
        {
            STEREO_LOG(
                "VS_VARIABLE_IN result=%u type=%u storage=%u",
                in[i + 2],
                in[i + 1],
                in[i + 3]);
        }
        if (opx == SpvOpTypeSampledImage && wcx >= 3)
        {
            STEREO_LOG(
                "VS_SAMPLED_IMAGE_IN result=%u imageType=%u",
                in[i + 1],
                in[i + 2]);
        }
        if (!ins_ann &&
            (opx == SpvOpTypeVoid ||
             opx == SpvOpTypeBool ||
             opx == SpvOpTypeInt ||
             opx == SpvOpTypeFloat ||
             opx == SpvOpTypeVector ||
             opx == SpvOpTypeMatrix ||
             opx == SpvOpTypeImage ||
             opx == SpvOpTypeSampler ||
             opx == SpvOpTypeSampledImage ||
             opx == SpvOpTypeArray ||
             opx == SpvOpTypeRuntimeArray ||
             opx == SpvOpTypeStruct ||
             opx == SpvOpTypeOpaque ||
             opx == SpvOpTypePointer ||
             opx == SpvOpTypeFunction ||
             opx == SpvOpTypeForwardPointer ||
             opx == SpvOpConstantTrue ||
             opx == SpvOpConstantFalse ||
             opx == SpvOpConstant ||
             opx == SpvOpConstantComposite ||
             opx == SpvOpVariable))
        {
            ins_ann = i;
        }
        if (opx == SpvOpFunction)
        {
            if (!ins_t)
                ins_t = i;
            in_entry_function =
                (wcx >= 4 &&
                 in[i + 2] ==
                 (m.position_function ?
                  m.position_function :
                  m.entry_function));
        }
        if (in_entry_function &&
            opx == SpvOpReturn)
        {
            ins_b = i;
        }
        if (in_entry_function &&
            opx == SpvOpFunctionEnd)
        {
            break;
        }
        i += wcx;
    }
    if (!ins_t)
    {
        sb_free(&te);
        free_spv_provenance(&m);
        return false;
    }
    if (!is_gs && !ins_b)
    {
        sb_free(&te);
        free_spv_provenance(&m);
        return false;
    }
    bool need_mv_cap =
        id_inj_view &&
        !m.has_mv_cap;
    bool mv_done = false;
    bool ann_done = false;
    bool te_done = false;
    bool body_done = false;
    bool psb_cap_done = false;
    bool psb_ext_done = false;
    /* Rebuild the SPIR-V module:
     * - add MultiView capability if required
     * - insert declarations
     * - extend entry point interface
     * - inject stereo body
     */
    SpvBuf ob;
    if (!sb_init(&ob, in_c + te.n + 64))
    {
        sb_free(&te);
        free_spv_provenance(&m);
        return false;
    }
    STEREO_LOG(
        "SPV_HEADER version=0x%08X generator=0x%08X bound=%u",
        in[1],
        in[2],
        in[3]);
    uint32_t spv_version = in[1];
    bool need_mv_ext =
        need_mv_cap &&
        ((spv_version >> 16) == 1) &&
        (((spv_version >> 8) & 0xff) == 0);
    STEREO_LOG(
        "SPV_MULTIVIEW version=0x%08X needExt=%u needCap=%u",
        spv_version,
        need_mv_ext,
        need_mv_cap);
    /* Header only. We'll inject after the last OpCapability. */
    sb_push_n(&ob, in, 5);
    bool ext_done = false;
    for (size_t i = 5; i < in_c;)
    {
        if (!mv_done && need_mv_cap)
        {
            uint32_t c[] =
            {
                op_(SpvOpCapability, 2),
                SpvCapabilityMultiView
            };
            sb_push_n(&ob, c, 2);
            mv_done = true;
        }
        if (!psb_cap_done && dyn_on && dyn_need_cap)
        {
            uint32_t c[] =
            {
                op_(SpvOpCapability, 2),
                SpvCapabilityPhysicalStorageBufferAddresses
            };
            sb_push_n(&ob, c, 2);
            psb_cap_done = true;
        }
        if (!ann_done && i == ins_ann)
        {
            sb_push_n(&ob, ann.w, ann.n);
            ann_done = true;
        }
        if (!te_done && i == ins_t)
        {
            sb_push_n(&ob, te.w, te.n);
            te_done = true;
        }
        uint32_t opx = in[i] & 0xffff;
        uint32_t wcx = in[i] >> 16;
        if (!wcx || i + wcx > in_c)
            break;
        /* After the final OpCapability, emit OpExtension if required. */
        if (!ext_done &&
            need_mv_ext &&
            opx != SpvOpCapability)
        {
            uint32_t e[] =
            {
                op_(SpvOpExtension, 6),
                0x5F565053, /* SPV_ */
                0x5F52484B, /* KHR_ */
                0x746C756D, /* mult */
                0x65697669, /* ivie */
                0x00000077  /* w */
            };
            sb_push_n(&ob, e, 6);
            ext_done = true;
        }
        if (!psb_ext_done && dyn_on && dyn_need_ext && opx != SpvOpCapability)
        {
            /* "SPV_KHR_physical_storage_buffer" (needed below SPIR-V 1.5) */
            const char *ext = "SPV_KHR_physical_storage_buffer";
            uint32_t e[9] = { op_(SpvOpExtension, 9), 0, 0, 0, 0, 0, 0, 0, 0 };
            memcpy(&e[1], ext, strlen(ext));
            sb_push_n(&ob, e, 9);
            psb_ext_done = true;
        }
        if (dyn_on && dyn_patch_model &&
            opx == SpvOpMemoryModel && wcx >= 3 &&
            in[i + 1] == SpvAddressingModelLogical)
        {
            uint32_t w[] =
            {
                op_(SpvOpMemoryModel, 3),
                SpvAddressingModelPhysicalStorageBuffer64,
                in[i + 2]
            };
            sb_push_n(&ob, w, 3);
            i += wcx;
            continue;
        }
        if (id_inj_view &&
            opx == SpvOpEntryPoint &&
            wcx >= 4 &&
            (in[i + 1] == SpvExecVertex ||
             in[i + 1] == SpvExecGeometry ||
             in[i + 1] == SpvExecTessEval))
        {
            bool target_entry =
                (wcx >= 3 &&
                 in[i + 2] == m.entry_function);
            if (target_entry)
            {
                sb_push(
                    &ob,
                    ((wcx + 1) << 16) |
                    SpvOpEntryPoint);
                sb_push_n(
                    &ob,
                    &in[i + 1],
                    wcx - 1);
                sb_push(
                    &ob,
                    id_inj_view);
            }
            else
            {
                sb_push_n(
                    &ob,
                    &in[i],
                    wcx);
            }
            i += wcx;
            continue;
        }
        STEREO_LOG(
            "VS_PATCH_SUMMARY pipeline=%u projFound=%u viewBuiltin=%u projMode=%u "
            "projVar=%u members=0x%X matrixOps=%u directPos=%u",
            dbg ? dbg->pipeline_index : 0,
            m.proj_found,
            m.has_viewindex_builtin,
            projection_mode,
            dbg ? dbg->proj_var : 0,
            dbg ? dbg->proj_member_mask : 0,
            dbg ? dbg->has_matrix_ops : 0,
            dbg ? dbg->direct_position_write : 0);
        if (is_gs &&
            opx == SpvOpEmitVertex)
        {
            emit_body(
                &ob,
                &bc,
                &nid);
        }
        if (!is_gs &&
            !body_done &&
            i == ins_b)
        {
            emit_body(
                &ob,
                &bc,
                &nid);
            body_done = true;
        }
        if (opx == SpvOpConstantComposite && wcx >= 4)
        {
            bool has_spec_operand = false;
            for (uint32_t operand = 3; operand < wcx && !has_spec_operand; ++operand)
            {
                uint32_t operand_id = in[i + operand];
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (!sw || scan + sw > in_c)
                        break;
                    if ((sop == SpvOpSpecConstantTrue || sop == SpvOpSpecConstantFalse || sop == SpvOpSpecConstant || sop == SpvOpSpecConstantComposite || sop == SpvOpSpecConstantOp) && sw >= 3 && in[scan + 2] == operand_id)
                    {
                        has_spec_operand = true;
                        break;
                    }
                    scan += sw;
                }
            }
            if (has_spec_operand)
            {
                sb_push(&ob, ((wcx << 16) | SpvOpSpecConstantComposite));
                sb_push_n(&ob, &in[i + 1], wcx - 1);
                i += wcx;
                continue;
            }
        }
        if (opx == SpvOpSelect &&
            wcx >= 6 &&
            id_v4bt &&
            in[i + 1] == m.v4t)
        {
            uint32_t cond = in[i + 3];
            uint32_t cond_type =
            spirv_get_value_type(
                in,
                in_c,
                cond);
            if (cond_type == bt_for_types)
            {
                uint32_t vec_cond = nid++;
                uint32_t cw[] =
                {
                    op_(SpvOpCompositeConstruct, 7),
                    id_v4bt,
                    vec_cond,
                    cond,
                    cond,
                    cond,
                    cond
                };
                sb_push_n(&ob, cw, 7);
                uint32_t sw[] =
                {
                    op_(SpvOpSelect, 6),
                    in[i + 1],
                    in[i + 2],
                    vec_cond,
                    in[i + 4],
                    in[i + 5]
                };
                sb_push_n(&ob, sw, 6);
                STEREO_LOG(
                    "VS_PATCH_SELECT "
                    "result=%u "
                    "cond=%u "
                    "condType=%u "
                    "vecCond=%u "
                    "vecType=%u",
                    in[i + 2],
                    cond,
                    cond_type,
                    vec_cond,
                    id_v4bt);
                i += wcx;
                continue;
            }
        }
        if (opx == SpvOpStore &&
            wcx >= 3)
        {
            uint32_t ptr_id = in[i + 1];
            uint32_t obj_id = in[i + 2];
            uint32_t ptr_type =
            spirv_get_pointer_pointee_type(
                in,
                in_c,
                ptr_id);
            uint32_t obj_type =
            spirv_get_value_type(
                in,
                in_c,
                obj_id);
            STEREO_LOG(
                "VS_PATCH_STORE_CHECK "
                "ptr=%u "
                "ptrType=%u "
                "obj=%u "
                "objType=%u",
                ptr_id,
                ptr_type,
                obj_id,
                obj_type);
            if (ptr_type &&
                obj_type &&
                ptr_type != obj_type)
            {
                STEREO_LOG(
                    "VS_PATCH_STORE_TYPE "
                    "ptr=%u "
                    "ptrType=%u "
                    "obj=%u "
                    "objType=%u",
                    ptr_id,
                    ptr_type,
                    obj_id,
                    obj_type);
                if (obj_type == m.v4t &&
                    spirv_is_vector_type(
                        in,
                        in_c,
                        ptr_type,
                        m.ft,
                        3))
                {
                    uint32_t repaired = nid++;
                    uint32_t rw[] =
                    {
                        op_(SpvOpVectorShuffle, 8),
                        ptr_type,
                        repaired,
                        obj_id,
                        obj_id,
                        0,
                        1,
                        2
                    };
                    sb_push_n(
                        &ob,
                        rw,
                        8);
                    uint32_t sw[] =
                    {
                        op_(SpvOpStore, 3),
                        ptr_id,
                        repaired
                    };
                    sb_push_n(
                        &ob,
                        sw,
                        3);
                    STEREO_LOG(
                        "VS_PATCH_STORE_REPAIR "
                        "ptr=%u "
                        "ptrType=%u "
                        "obj=%u "
                        "objType=%u "
                        "repaired=%u",
                        ptr_id,
                        ptr_type,
                        obj_id,
                        obj_type,
                        repaired);
                    i += wcx;
                    continue;
                }
            }
        }
        sb_push_n(
            &ob,
            &in[i],
            wcx);
        i += wcx;
    }
    /* Module contained only capabilities before declarations. */
    if (!ext_done && need_mv_ext)
    {
        uint32_t e[] =
        {
            op_(SpvOpExtension, 6),
            0x5F565053,
            0x5F52484B,
            0x746C756D,
            0x65697669,
            0x00000077
        };
        sb_push_n(&ob, e, 6);
    }
    if (!ann_done)
        sb_push_n(&ob, ann.w, ann.n);
    if (!te_done)
        sb_push_n(&ob, te.w, te.n);
    /* Verify OpVariable declarations after rewriting */
    for (size_t j = 5; j < ob.n;)
    {
        uint32_t opj = ob.w[j] & 0xffff;
        uint32_t wcj = ob.w[j] >> 16;
        if (opj == SpvOpVariable &&
            wcj >= 4 &&
            ob.w[j + 2] == id_inj_view)
        {
            STEREO_LOG(
                "VS_VIEW_VAR_DEF "
                "result=%u "
                "ptrType=%u "
                "storage=%u",
                ob.w[j + 2],
                ob.w[j + 1],
                ob.w[j + 3]);
        }
        if ((opj == SpvOpTypePointer ||
             opj == SpvOpTypeInt ||
             opj == SpvOpTypeVector) &&
            wcj >= 2)
        {
            STEREO_LOG(
                "VS_TYPE_OUT opcode=%u (%s) id=%u",
                opj,
                spv_op_name(opj),
                ob.w[j + 1]);
        }
        if (opj == SpvOpTypeSampledImage && wcj >= 3)
        {
            STEREO_LOG(
                "VS_SAMPLED_IMAGE_OUT result=%u imageType=%u",
                ob.w[j + 1],
                ob.w[j + 2]);
        }
        if (!wcj || j + wcj > ob.n)
            break;
        if (opj == SpvOpVariable && wcj >= 4)
        {
            STEREO_LOG(
                "VS_VARIABLE_OUT result=%u type=%u storage=%u",
                ob.w[j + 2],
                ob.w[j + 1],
                ob.w[j + 3]);
        }
        if (opj == SpvOpTypePointer && wcj >= 4)
        {
            STEREO_LOG(
                "VS_TYPE_POINTER_OUT id=%u storage=%u pointee=%u",
                ob.w[j + 1],
                ob.w[j + 2],
                ob.w[j + 3]);
        }
        if (opj == SpvOpTypeInt && wcj >= 4)
        {
            STEREO_LOG(
                "VS_TYPE_INT id=%u width=%u signed=%u",
                ob.w[j + 1],
                ob.w[j + 2],
                ob.w[j + 3]);
        }
        if (opj == SpvOpVariable &&
            wcj >= 4 &&
            ob.w[j + 2] == id_inj_view)
        {
            STEREO_LOG(
                "VS_VIEW_VAR type=%u storage=%u",
                ob.w[j + 1],
                ob.w[j + 3]);
        }
        j += wcj;
    }
    sb_free(&ann);
    sb_free(&te);
    ob.w[3] = nid;
    for (size_t j = 5; j < ob.n;)
    {
        uint32_t op = ob.w[j] & 0xffff;
        uint32_t wc = ob.w[j] >> 16;
        if (op == SpvOpLoad && wc >= 4)
        {
            STEREO_LOG(
                "OUT_LOAD "
                "type=%u "
                "result=%u "
                "ptr=%u",
                ob.w[j + 1],
                ob.w[j + 2],
                ob.w[j + 3]);
            if (ob.w[j + 3] == m.view_var)
            {
                STEREO_LOG(
                    "VIEW_LOAD_FINAL type=%u ptr=%u expectedPtr=%u expectedType=%u",
                    ob.w[j + 1],
                    ob.w[j + 3],
                    m.view_var,
                    m.it);
                STEREO_LOG(
                    "VIEW_LOAD_FINAL_IDS result=%u type=%u ptr=%u",
                    ob.w[j + 2],
                    ob.w[j + 1],
                    ob.w[j + 3]);
            }
        }
        if (op == SpvOpStore && wc >= 3)
        {
            STEREO_LOG(
                "OUT_STORE "
                "ptr=%u "
                "value=%u "
                "targetPos=%u",
                ob.w[j + 1],
                ob.w[j + 2],
                m.pos_var);
        }
        if (!wc || j + wc > ob.n)
            break;
        j += wc;
    }
    *out = ob.w;
    *out_c = ob.n;
    /*
     * Finalize patched SPIR-V module.
     * Provenance tables are no longer needed after reconstruction.
     */
    free_spv_provenance(&m);
    return true;
}

void spirv_patched_free(uint32_t *w) { free(w); }

/* ══════════════════════════════════════════════════════════════════════════
 * Fragment shader analysis state
 *
 * Tracks descriptor ownership, sampled-image propagation and function
 * parameter forwarding so the patcher can determine which image accesses
 * should become array-layered. Future projection-matrix analysis will
 * extend this structure rather than introducing another scanner.
 * ══════════════════════════════════════════════════════════════════════════
 */

#define FS_MAX_IMG         64
#define FS_MAX_SI          64
#define FS_MAX_LOADS      512
#define FS_MAX_PARAMS     256
#define FS_MAX_CALLS      256
#define FS_MAX_FUNCTIONS   64
#define FS_MAX_VARS       128

typedef struct
{
    uint32_t id;           /* OpLoad result id */
    uint32_t source_id;    /* Original source SSA id */
    uint32_t owner_var;    /* Descriptor variable owning this resource */
    uint32_t binding;      /* Cached binding after fixup */
    /* ---- Projection provenance ---- */
    bool     from_projection;
    bool     from_view;
} FsLoadInfo;

typedef struct
{
    uint32_t id;
    uint32_t type;
    uint32_t function_id;
    uint32_t index;
} FsParameterInfo;

typedef struct
{
    uint32_t id;
    uint32_t first_param;
    uint32_t type_id;
} FsFunctionInfo;

typedef struct
{
    uint32_t function_id;
    uint32_t parameter_index; /* temporary parameter slot */
    uint32_t parameter_id;    /* resolved parameter id */
    uint32_t argument_var;    /* SSA id passed to the call */
} FsCallInfo;

typedef struct
{
    uint32_t id;
    uint32_t type;
    uint32_t storage;
    uint32_t set;
    uint32_t binding;
    uint32_t location;
    bool     is_projection_ubo;
} FsVariableInfo;

typedef struct
{
    uint32_t target;
    uint32_t binding;
    uint32_t set;
    uint32_t location;
} FsDecorationInfo;

typedef struct
{
    uint32_t id;
    uint32_t sampled_type_id;
    uint32_t sampled_type;
    uint32_t dim;
    uint32_t depth;
    uint32_t arrayed;
    uint32_t ms;
    uint32_t sampled;
    uint32_t format;
    bool     patchable;
    uint32_t pointer_type;
    uint32_t owner_var;
    uint32_t binding;
    uint32_t set;
    bool     stereo;
    uint32_t replacement_type; /* existing array image type if reused */
    uint32_t replacement_pointer_type;
    uint32_t replacement_sampled_type;
    uint32_t runtime_array_type;
    uint32_t descriptor_pointer_type;
    uint32_t replacement_runtime_array_type;
    uint32_t replacement_descriptor_pointer_type;
} FsImageInfo;

typedef struct
{
    //Image type declarations
    FsImageInfo images[FS_MAX_IMG];
    uint32_t    n_img;
    //Sampled-image type declarations
    uint32_t si_ids[FS_MAX_SI];
    uint32_t n_si;
    //Resource ownership tables
    FsLoadInfo loads[FS_MAX_LOADS];
    uint32_t   n_load;
    FsParameterInfo params[FS_MAX_PARAMS];
    uint32_t        n_param;
    FsCallInfo calls[FS_MAX_CALLS];
    uint32_t   n_call;
    //Descriptor variables
    FsVariableInfo vars[FS_MAX_VARS];
    uint32_t       n_var;
    //Decorations
    FsDecorationInfo decorations[FS_MAX_VARS];
    uint32_t         n_dec;
    //Cached SPIR-V types
    uint32_t float_id;
    uint32_t int_id;
    uint32_t uint_id;
    uint32_t v2int_id;
    uint32_t v2uint_id;
    uint32_t v3int_id;
    uint32_t v3uint_id;
    uint32_t v3float_id;
    uint32_t ptr_int_in_id;
    uint32_t vi_var_id;
    bool     has_mv_cap;
    //Entry point information
    size_t ep_word;
    size_t fn_word;
    //Function table
    FsFunctionInfo functions[FS_MAX_FUNCTIONS];
    uint32_t       n_function;
    //Current function during prescan
    bool     in_function;
    uint32_t current_function_id;
    uint32_t current_param_index;
} FsScan;

static bool
fs_id_in(
    const uint32_t *arr,
    uint32_t n,
    uint32_t id)
{
    for (uint32_t i = 0; i < n; i++)
    {
        if (arr[i] == id)
            return true;
    }

    return false;
}

static int
fs_var_index(
    const FsScan *s,
    uint32_t id)
{
    if (!s)
        return -1;

    for (uint32_t i = 0; i < s->n_var; ++i)
    {
        if (s->vars[i].id == id)
            return (int)i;
    }

    return -1;
}

static uint32_t
fs_descriptor_image_type(
    const uint32_t *spv,
    size_t word_count,
    uint32_t type_id)
{
    for (uint32_t depth = 0; depth < 8; ++depth)
    {
        bool found = false;
        for (size_t i = 5; i < word_count;)
        {
            uint32_t wc = spv[i] >> 16;
            uint32_t op = spv[i] & 0xffffu;
            if (!wc || i + wc > word_count)
                break;
            if (wc >= 2 && spv[i + 1] == type_id)
            {
                if (op == SpvOpTypeImage)
                    return type_id;
                if (op == SpvOpTypePointer && wc >= 4)
                    type_id = spv[i + 3];
                else if ((op == SpvOpTypeSampledImage ||
                          op == SpvOpTypeArray ||
                          op == SpvOpTypeRuntimeArray) && wc >= 3)
                    type_id = spv[i + 2];
                else
                {
                    i += wc;
                    continue;
                }
                found = true;
                break;
            }
            i += wc;
        }
        if (!found)
            return 0;
    }
    return 0;
}

static void
fs_dump_descriptor_chain(
    const FsScan *s,
    const uint32_t *spv,
    size_t word_count,
    uint32_t descriptor_var)
{
    int vi = fs_var_index(s, descriptor_var);
    if (vi < 0)
        return;
    uint32_t type_id = s->vars[vi].type;
    STEREO_LOG(
        "FS_RESOURCE descriptor=%u varType=%u",
        descriptor_var,
        type_id);
    for (size_t i = 5; i < word_count; )
    {
        uint32_t wc = spv[i] >> 16;
        uint32_t op = spv[i] & 0xffff;
        if (!wc || i + wc > word_count)
            break;
        if ((op == SpvOpTypePointer ||
             op == SpvOpTypeSampledImage ||
             op == SpvOpTypeImage) &&
            spv[i + 1] == type_id)
        {
            STEREO_LOG(
                "FS_RESOURCE_TYPE id=%u op=%s",
                type_id,
                spv_op_name(op));
            if (op == SpvOpTypePointer && wc >= 4)
            {
                STEREO_LOG(
                    "FS_POINTER elementType=%u storage=%u",
                    spv[i + 3],
                    spv[i + 2]);
                type_id = spv[i + 3];
                i = 5;
                continue;
            }
            if (op == SpvOpTypeSampledImage && wc >= 3)
            {
                STEREO_LOG(
                    "FS_SAMPLED_IMAGE imageType=%u",
                    spv[i + 2]);
                type_id = spv[i + 2];
                i = 5;
                continue;
            }
            if (op == SpvOpTypeImage && wc >= 9)
            {
                STEREO_LOG(
                    "FS_IMAGE_TYPE sampledType=%u dim=%u depth=%u arrayed=%u ms=%u sampled=%u format=%u",
                    spv[i + 2],
                    spv[i + 3],
                    spv[i + 4],
                    spv[i + 5],
                    spv[i + 6],
                    spv[i + 7],
                    spv[i + 8]);
                break;
            }
        }
        i += wc;
    }
}

static int
fs_dec_index(
    const FsScan *s,
    uint32_t target)
{
    if (!s)
        return -1;

    for (uint32_t i = 0; i < s->n_dec; ++i)
    {
        if (s->decorations[i].target == target)
            return (int)i;
    }

    return -1;
}

/*
 * Returns true only for descriptors backed by upgraded stereo render
 * targets. Material textures, lookup tables and other resources remain
 * regular sampler2D objects.
 */
static bool
fs_binding_is_stereo_attachment(
const FsScan *s,
uint32_t var)
{
    int vi = fs_var_index(s, var);
    if (vi < 0)
    {
        STEREO_LOG(
            "FS_BINDING_LOOKUP_FAIL var=%u",
            var);
        return false;
    }
    const FsVariableInfo *v = &s->vars[vi];
    STEREO_LOG(
        "FS_BINDING_INFO var=%u type=%u storage=%u set=%u binding=%u",
        v->id,
        v->type,
        v->storage,
        v->set,
        v->binding);
    STEREO_LOG(
        "FS_BINDING_TYPE var=%u "
        "storage=%u "
        "type=%u "
        "sampledImage=%u "
        "n_img=%u",
        v->id,
        v->storage,
        v->type,
        s->n_img);
    /*
     * Input attachments are framebuffer attachments.
     */
    if (v->storage == SpvStorageClassInput)
    {
        STEREO_LOG(
            "FS_BINDING_INPUT_ATTACHMENT var=%u stereo=1",
            var);
        return true;
    }
    /*
     * Deferred rendering attachments:
     *
     * set 0 binding 0 = depth/position
     * set 0 binding 1 = normal
     * set 0 binding 2 = albedo
     * set 0 binding 3 = specular
     * set 0 binding 4 = SSAO/deferred intermediate
     *
     * Existing array textures are material resources, not stereo
     * render targets. Never append ViewIndex to their layer coordinates.
     */
    if (v->storage != SpvStorageClassUniformConstant ||
        v->binding > 4)
    {
        STEREO_LOG(
            "FS_BINDING_SKIP_STEREO var=%u set=%u binding=%u storage=%u reason=descriptor_layout",
            var,
            v->set,
            v->binding,
            v->storage);
        return false;
    }
    bool has_image = false;
    bool stereo = false;
    for (uint32_t i = 0; i < s->n_img; ++i)
    {
        const FsImageInfo *img = &s->images[i];
        if (img->owner_var != var)
            continue;
        has_image = true;
        bool arrayed_stereo_binding =
            v->set == 1 && v->binding <= 1;
        if (img->dim != SpvDim2D ||
            (img->arrayed && !arrayed_stereo_binding))
        {
            STEREO_LOG(
                "FS_BINDING_SKIP_STEREO var=%u image=%u dim=%u arrayed=%u set=%u binding=%u reason=non_stereo_image",
                var,
                img->id,
                img->dim,
                img->arrayed,
                v->set,
                v->binding);
            return false;
        }
        stereo = true;
        STEREO_LOG(
            "FS_BINDING_IMAGE_CLASSIFY var=%u image=%u set=%u binding=%u arrayed=%u stereo=1 conversion=%u",
            var,
            img->id,
            v->set,
            v->binding,
            img->arrayed,
            img->patchable);
    }
    stereo = stereo && has_image;
    STEREO_LOG(
        "FS_BINDING_RESULT "
        "var=%u "
        "storage=%u "
        "set=%u "
        "binding=%u "
        "stereo=%u",
        var,
        v->storage,
        v->set,
        v->binding,
        stereo);
    return stereo;
}

static uint32_t fs_result_type_of(FsScan *s,
    const uint32_t *in,
    size_t in_c,
    uint32_t result_id)
{
    for (size_t i = 5; i < in_c;)
    {
        uint32_t wc = in[i] >> 16;
        uint32_t op = in[i] & 0xffff;
        if (!wc)
            break;
        if ((op == SpvOpCompositeConstruct ||
             op == SpvOpConstant ||
             op == SpvOpConstantComposite ||
             op == SpvOpCompositeExtract ||
             op == SpvOpVectorShuffle ||
             op == SpvOpLoad ||
             op == SpvOpAccessChain ||
             op == SpvOpCopyObject ||
             op == SpvOpBitcast ||
             op == SpvOpPhi ||
             op == SpvOpImageFetch) &&
            wc >= 3 &&
            in[i + 2] == result_id)
        {
            return in[i + 1];
        }
        i += wc;
    }
    return 0;
}

static bool
fs_should_patch_sample(
    const FsScan *s,
    uint64_t spv_hash,
    uint32_t descriptor_var)
{
    int vi = fs_var_index(s, descriptor_var);
    if (vi < 0)
        return false;
    uint32_t binding = s->vars[vi].binding;
    uint32_t set     = s->vars[vi].set;
    ///*
    // * SSAO noise is a mono lookup texture. In the SSAO generator shader
    // * (35d504ebec7cf2d7) it must not be arrayed or ViewIndex-shifted.
    // */
    //if (spv_hash == 0x35d504ebec7cf2d7ULL && binding == 2)
    //{
    //    STEREO_LOG(
    //        "FS_SAMPLE_SKIP_NOISE "
    //        "hash=%016llx "
    //        "descriptor=%u "
    //        "set=%u "
    //        "binding=%u "
    //        "storage=%u "
    //        "type=%u",
    //        (unsigned long long)spv_hash,
    //        descriptor_var,
    //        set,
    //        binding,
    //        s->vars[vi].storage,
    //        s->vars[vi].type);
    //    STEREO_LOG(
    //        "FS_NOISE_REASON "
    //        "hash=%016llx "
    //        "descriptor=%u "
    //        "set=%u "
    //        "binding=%u "
    //        "reason=SSAO_NOISE_BINDING2",
    //        (unsigned long long)spv_hash,
    //        descriptor_var,
    //        set,
    //        binding);
    //    return false;
    //}
    STEREO_LOG(
        "FS_PATCH_DECISION "
        "hash=%016llx "
        "descriptor=%u "
        "set=%u "
        "binding=%u",
        (unsigned long long)spv_hash,
        descriptor_var,
        set,
        binding);
    return fs_binding_is_stereo_attachment(s, descriptor_var);
}

/*
 * Human-readable SPIR-V opcode names used only for diagnostics.
 * Keep this table small and focused on image/texture operations that
 * the fragment shader patcher cares about.
 */
static const char *
spv_op_name(uint32_t op)
{
    switch (op)
    {
    case SpvOpCopyObject:
        return "OpCopyObject";
    case SpvOpVariable:
        return "OpVariable";
    case SpvOpLoad:
        return "OpLoad";
    case SpvOpSampledImage:
        return "OpSampledImage";
    case SpvOpImage:
        return "OpImage";
    case SpvOpImageSampleImplicitLod:
        return "OpImageSampleImplicitLod";
    case SpvOpImageQuerySize:
        return "OpImageQuerySize";
    case SpvOpImageQuerySizeLod:
        return "OpImageQuerySizeLod";
    case SpvOpImageSampleExplicitLod:
        return "OpImageSampleExplicitLod";
    case SpvOpImageSampleDrefImplicitLod:
        return "OpImageSampleDrefImplicitLod";
    case SpvOpImageSampleDrefExplicitLod:
        return "OpImageSampleDrefExplicitLod";
    case SpvOpImageGather:
        return "OpImageGather";
    case SpvOpImageDrefGather:
        return "OpImageDrefGather";
    case SpvOpImageFetch:
        return "OpImageFetch";
    case SpvOpImageRead:
        return "OpImageRead";
    case SpvOpImageWrite:
        return "OpImageWrite";
    case SpvOpImageSparseSampleImplicitLod:
        return "OpImageSparseSampleImplicitLod";
    case SpvOpImageSparseSampleExplicitLod:
        return "OpImageSparseSampleExplicitLod";
    case SpvOpImageSparseFetch:
        return "OpImageSparseFetch";
    case SpvOpImageSparseRead:
        return "OpImageSparseRead";
    case SpvOpImageSparseTexelsResident:
        return "OpImageSparseTexelsResident";
    case SpvOpFunctionParameter:
        return "OpFunctionParameter";
    default:
        return "Unknown";
    }
}

static bool
fs_is_image_related_type(
    const FsScan *s,
    uint32_t type)
{
    if (!s)
        return false;

    for (uint32_t i = 0; i < s->n_img; ++i)
    {
        if (s->images[i].id == type)
            return true;
    }

    for (uint32_t i = 0; i < s->n_si; ++i)
    {
        if (s->si_ids[i] == type)
            return true;
    }

    return false;
}

/*═══════════════════════════════════════════════════════════════════════
 * FsScan lookup helpers
 *
 * These provide a single implementation for common table lookups used
 * throughout the fragment shader parser.
 *═══════════════════════════════════════════════════════════════════════*/
static int
fs_find_function(
    const FsScan *s,
    uint32_t function_id)
{
    if (!s)
        return -1;
    for (uint32_t i = 0; i < s->n_function; ++i)
    {
        if (s->functions[i].id == function_id)
            return (int)i;
    }
    return -1;
}
static int
fs_find_load(
    const FsScan *s,
    uint32_t value_id)
{
    if (!s)
    {
        STEREO_LOG(
            "FS_FIND_LOAD_MISS value=%u",
            value_id);
        return -1;
    }
    for (uint32_t i = 0; i < s->n_load; ++i)
    {
        if (s->loads[i].id == value_id)
        {
            return (int)i;
        }
    }
    STEREO_LOG(
        "FS_FIND_LOAD_MISS value=%u",
        value_id);
    return -1;
}
static int
fs_find_parameter(
    const FsScan *s,
    uint32_t parameter_id)
{
    if (!s)
        return -1;
    for (uint32_t i = 0; i < s->n_param; ++i)
    {
        if (s->params[i].id == parameter_id)
            return (int)i;
    }
    return -1;
}
static int
fs_find_call_parameter(
    const FsScan *s,
    uint32_t parameter_id)
{
    if (!s)
        return -1;
    for (uint32_t i = 0; i < s->n_call; ++i)
    {
        if (s->calls[i].parameter_id == parameter_id)
            return (int)i;
    }
    return -1;
}
/*═══════════════════════════════════════════════════════════════════════
 * Ownership helpers
 *═══════════════════════════════════════════════════════════════════════*/
/*
 * Record ownership of an SSA value that ultimately represents an image,
 * sampled image, or image object.
 *
 * The mapping is:
 *
 *     SSA value  --->  descriptor variable
 *
 * If the SSA value is already known (for example after propagation through
 * OpImage or OpCopyObject), simply update the owner instead of creating a
 * duplicate entry.
 */
static void
fs_add_load_mapping(
    FsScan *s,
    uint32_t value_id,
    uint32_t owner)
{
    if (!s)
        return;
    int index =
        fs_find_load(
            s,
            value_id);
    if (index >= 0)
    {
        s->loads[index].owner_var = owner;
        STEREO_LOG(
            "FS_LOAD_UPDATE id=%u owner=%u index=%d",
            value_id,
            owner,
            index);
        return;
    }
    if (s->n_load >= FS_MAX_LOADS)
    {
        STEREO_LOG(
            "FS_LOAD_OVERFLOW id=%u",
            value_id);
        return;
    }
    FsLoadInfo *load =
        &s->loads[s->n_load++];
    memset(
        load,
        0,
        sizeof(*load));
    load->id =
        value_id;
    load->owner_var =
        owner;
    load->source_id =
        value_id;
    load->binding =
        0xffffffffu;
    STEREO_LOG(
        "FS_LOAD_ADD id=%u owner=%u index=%u",
        value_id,
        owner,
        s->n_load - 1);
}
/*
 * Resolve the descriptor variable that owns a given SSA image value.
 *
 * The load table records ownership propagation through image-producing
 * instructions (OpLoad → OpImage → OpCopyObject → OpSampledImage, etc.).
 *
 * Returns true if ownership is known.
 */
static bool
fs_resolve_load_owner(
    const FsScan *s,
    uint32_t value_id,
    uint32_t *owner)
{
    if (!s)
        return false;
    int index =
        fs_find_load(
            s,
            value_id);
    if (index < 0)
    {
        STEREO_LOG(
            "FS_OWNER_LOOKUP_MISS value=%u",
            value_id);
        return false;
    }
    if (owner)
    {
        *owner =
            s->loads[index].owner_var;
    }
    STEREO_LOG(
        "FS_OWNER_LOOKUP value=%u owner=%u index=%d",
        value_id,
        s->loads[index].owner_var,
        index);
    return true;
}
/*═══════════════════════════════════════════════════════════════════════
 * Instruction scanners
 *═══════════════════════════════════════════════════════════════════════*/

static uint32_t
fs_find_matching_sampled_image(
    const uint32_t *in,
    size_t in_c,
    uint32_t image_type)
{
    for (size_t i = 5; i < in_c;)
    {
        uint32_t wc = in[i] >> 16;
        uint32_t op = in[i] & 0xffff;
        if (!wc || i + wc > in_c)
            break;
        if (op == SpvOpTypeSampledImage &&
            wc >= 3 &&
            in[i + 2] == image_type)
        {
            return in[i + 1];
        }
        i += wc;
    }
    return 0;
}
static uint32_t
fs_find_matching_image_type(
    const uint32_t *in,
    size_t in_c,
    uint32_t sampled_type,
    uint32_t dim,
    uint32_t depth,
    uint32_t arrayed,
    uint32_t ms,
    uint32_t sampled,
    uint32_t format)
{
    for (size_t i = 5; i < in_c;)
    {
        uint32_t wc = in[i] >> 16;
        uint32_t op = in[i] & 0xffff;
        if (!wc || i + wc > in_c)
            break;
        if (op == SpvOpTypeImage &&
            wc >= 9 &&
            in[i + 2] == sampled_type &&
            in[i + 3] == dim &&
            in[i + 4] == depth &&
            in[i + 5] == arrayed &&
            in[i + 6] == ms &&
            in[i + 7] == sampled &&
            in[i + 8] == format)
        {
            return in[i + 1];
        }
        i += wc;
    }
    return 0;
}

static int
fs_find_matching_array_image(FsScan *s, const FsImageInfo *src)
{
    for (uint32_t i = 0; i < s->n_img; ++i)
    {
        const FsImageInfo *img = &s->images[i];
        STEREO_LOG(
            "FS_MATCH_CHECK cur=%u cand=%u "
            "sampledImage=%u/%u dim=%u/%u depth=%u/%u "
            "arr=%u/%u ms=%u/%u sampled=%u/%u fmt=%u/%u",
            src->id,
            img->id,
            src->sampled_type, img->sampled_type,
            src->dim,          img->dim,
            src->depth,        img->depth,
            src->arrayed,      img->arrayed,
            src->ms,           img->ms,
            src->sampled,      img->sampled,
            src->format,       img->format);
        /* OpTypeSampledImage wrappers may differ while the underlying
         * OpTypeImage declarations are identical. Ignore wrapper ids. */
        if (img->id           == src->id)           continue;
        if (img->dim          != src->dim)          continue;
        if (img->depth        != src->depth)        continue;
        if (img->ms           != src->ms)           continue;
        if (img->sampled      != src->sampled)      continue;
        if (img->format       != src->format)       continue;
        if (img->arrayed == 1)
        {
            STEREO_LOG(
                "FS_MATCH_FOUND src=%u reuse=%u",
                src->id,
                img->id);
            return (int)i;
        }
    }
    return -1;
}

static int
fs_find_image_by_sampled_image(
    FsScan *s,
    uint32_t sampled_image_type)
{
    STEREO_LOG(
        "FS_FIND_IMAGE_BY_SAMPLE target=%u n_img=%u",
        sampled_image_type,
        s->n_img);
    for (uint32_t i = 0; i < s->n_img; ++i)
    {
        STEREO_LOG(
            "FS_FIND_IMAGE_BY_SAMPLE_ENTRY idx=%u img=%u sampled=%u sampled_id=%u",
            i,
            s->images[i].id,
            s->images[i].sampled_type,
            s->images[i].sampled_type_id);
        STEREO_LOG(
            "FS_FIND_COMPARE target=%u sampled=%u sampled_id=%u",
            sampled_image_type,
            s->images[i].sampled_type,
            s->images[i].sampled_type_id);
        if (s->images[i].sampled_type_id == sampled_image_type)
            return (int)i;
    }
    return -1;
}

static int
fs_find_image_by_owner(
    FsScan *s,
    uint32_t owner_var)
{
    for (uint32_t i = 0; i < s->n_img; ++i)
    {
        if (s->images[i].owner_var == owner_var)
            return (int)i;
    }
    return -1;
}

static void
fs_scan_type_instruction(
    FsScan *s,
    const uint32_t *ins,
    uint32_t op,
    uint32_t wc)
{
    if (!s || !ins)
        return;
    //if (wc >= 2)
    //{
    //    STEREO_LOG(
    //        "FS_TYPE_DECL id=%u opcode=%u",
    //        ins[1],
    //        op);
    //}
    switch (op)
    {
    case SpvOpTypeFloat:
        if (wc >= 3 && ins[2] == 32)
        {
            s->float_id = ins[1];
        }
        break;
    case SpvOpTypeInt:
        if (wc >= 4 &&
            ins[2] == 32)
        {
            if (ins[3] == 1)
                s->int_id = ins[1];
            else
                s->uint_id = ins[1];
            STEREO_LOG(
                "FS_TYPE_INT_DECL id=%u signed=%u int=%u uint=%u",
                ins[1],
                ins[3],
                s->int_id,
                s->uint_id);
        }
        break;
    case SpvOpTypeVector:
        if (wc >= 4)
        {
            if (ins[2] == s->int_id)
            {
                if (ins[3] == 2)
                    s->v2int_id = ins[1];
                else if (ins[3] == 3)
                    s->v3int_id = ins[1];
            }
            else if (ins[2] == s->uint_id)
            {
                if (ins[3] == 2)
                    s->v2uint_id = ins[1];
                else if (ins[3] == 3)
                    s->v3uint_id = ins[1];
            }
            else if (ins[2] == s->float_id &&
                     ins[3] == 3)
            {
                s->v3float_id = ins[1];
            }
        }
        break;
    case SpvOpTypeImage:
    {
        STEREO_LOG(
            "FS_SCAN_TYPEIMAGE id=%u sampledType=%u dim=%u depth=%u arrayed=%u ms=%u sampled=%u format=%u",
            (wc >= 2) ? ins[1] : 0,
            (wc >= 3) ? ins[2] : 0,
            (wc >= 4) ? ins[3] : 0,
            (wc >= 5) ? ins[4] : 0,
            (wc >= 6) ? ins[5] : 0,
            (wc >= 7) ? ins[6] : 0,
            (wc >= 8) ? ins[7] : 0,
            (wc >= 9) ? ins[8] : 0);
        if (wc < 9)
            break;
        uint32_t type_id      = ins[1];
        uint32_t sampled_type = ins[2];
        uint32_t dim          = ins[3];
        uint32_t depth        = ins[4];
        uint32_t arrayed      = ins[5];
        uint32_t ms           = ins[6];
        uint32_t sampled      = ins[7];
        uint32_t format       = ins[8];
        if (dim == SpvDim2D &&
            s->n_img < FS_MAX_IMG)
        {
            STEREO_LOG(
                "FS_NEW_IMAGE_SCAN "
                "idx=%u "
                "id=%u "
                "sampled=%u "
                "dim=%u "
                "arrayed=%u",
                s->n_img,
                type_id,
                sampled_type,
                dim,
                arrayed);
            FsImageInfo *img =
                &s->images[s->n_img++];
            STEREO_LOG(
                "FS_IMAGE_NEW idx=%u imageType=%u n_img=%u",
                s->n_img - 1,
                type_id,
                s->n_img);
            memset(img, 0, sizeof(*img));
            img->id               = type_id;
            img->sampled_type     = sampled_type;
            img->dim              = dim;
            img->depth            = depth;
            img->arrayed          = arrayed;
            img->ms               = ms;
            img->sampled          = sampled;
            img->format           = format;
            img->patchable        = (arrayed == 0);
            img->stereo           = false;
            img->replacement_type = 0;
            STEREO_LOG(
                "FS_IMAGE_FIELDS_INIT "
                "idx=%u "
                "id=%u "
                "sampled_type=%u "
                "dim=%u "
                "arrayed=%u "
                "stereo=%u",
                s->n_img - 1,
                img->id,
                img->sampled_type,
                img->dim,
                img->arrayed,
                img->stereo);
            STEREO_LOG(
                "FS_NEW_IMAGE_DONE "
                "idx=%u "
                "id=%u",
                s->n_img - 1,
                img->id);
            STEREO_LOG(
                "FS_ARRAY_TYPE_PATCH "
                "imageType=%u "
                "sampledType=%u "
                "arrayed_before=%u "
                "arrayed_after=%u",
                type_id,
                sampled_type,
                arrayed,
                1u);
            STEREO_LOG(
                "FS_BEFORE_ADD_LOG n_img=%u ptr=%p",
                s->n_img,
                (void *)s);
            STEREO_LOG(
                "FS_ADD_IMAGE idx=%u n_img=%u id=%u ptr=%p",
                s->n_img - 1,
                s->n_img,
                img->id,
                (void *)s);
        }
        STEREO_LOG(
            "FS_IMAGE_TABLE_SIZE n_img=%u",
            s->n_img);
        break;
    }
    case SpvOpTypeSampledImage:
    {
        STEREO_LOG(
            "FS_SAMPLED_BEGIN sampledType=%u imageType=%u n_img=%u",
            (wc >= 2) ? ins[1] : 0,
            (wc >= 3) ? ins[2] : 0,
            s->n_img);
        if (wc < 3)
            break;
        uint32_t sampled_image_id = ins[1];
        uint32_t image_type_id    = ins[2];
        STEREO_LOG(
            "FS_TYPE_SAMPLED_IMAGE id=%u imageType=%u",
            sampled_image_id,
            image_type_id);
        for (uint32_t ii = 0; ii < s->n_img; ++ii)
        {
            STEREO_LOG(
                "FS_SAMPLED_COMPARE idx=%u imageType=%u wanted=%u",
                ii,
                s->images[ii].id,
                image_type_id);
            if (s->images[ii].id == image_type_id)
            {
                STEREO_LOG(
                    "FS_SAMPLED_STORE idx=%u image=%u sampled=%u",
                    ii,
                    s->images[ii].id,
                    s->images[ii].sampled_type);
                /*
                 * Keep sampled_type as the OpTypeImage component type (%float, etc.).
                 * Store the OpTypeSampledImage wrapper separately.
                 */
                s->images[ii].sampled_type_id = sampled_image_id;
                STEREO_LOG(
                    "FS_IMAGE_TYPE_BIND "
                    "idx=%u "
                    "imageType=%u "
                    "sampledType=%u",
                    ii,
                    image_type_id,
                    sampled_image_id);
                STEREO_LOG(
                    "FS_TYPE_SAMPLED_IMAGE_MAP imageType=%u sampledImage=%u",
                    image_type_id,
                    sampled_image_id);
                break;
            }
        }
        if (s->n_si < FS_MAX_SI)
            s->si_ids[s->n_si++] = sampled_image_id;
        break;
    }
    case SpvOpTypeRuntimeArray:
        if (wc >= 3)
        {
            for (uint32_t img = 0; img < s->n_img; ++img)
            {
                if (s->images[img].id != ins[2] &&
                    s->images[img].sampled_type_id != ins[2])
                    continue;
                s->images[img].runtime_array_type = ins[1];
                STEREO_LOG(
                    "FS_RUNTIME_ARRAY_BIND image=%u runtimeArray=%u",
                    ins[2],
                    ins[1]);
                break;
            }
        }
        break;
    case SpvOpTypePointer:
        for (uint32_t img = 0; img < s->n_img; ++img)
        {
            STEREO_LOG(
                "FS_BEFORE_PTR idx=%u image=%u sampled=%u",
                img,
                s->images[img].id,
                s->images[img].sampled_type);
        }
        STEREO_LOG(
            "FS_TYPE_POINTER id=%u storage=%u target=%u",
            (wc >= 2) ? ins[1] : 0,
            (wc >= 3) ? ins[2] : 0,
            (wc >= 4) ? ins[3] : 0);
        if (wc >= 4 &&
            ins[2] == SpvStorageClassInput &&
            s->int_id &&
            ins[3] == s->int_id)
        {
            s->ptr_int_in_id = ins[1];
            STEREO_LOG(
                "FS_PTR_INT_INPUT id=%u",
                s->ptr_int_in_id);
        }
        if (wc >= 4)
        {
            for (uint32_t img = 0; img < s->n_img; ++img)
            {
                if (s->images[img].runtime_array_type != ins[3])
                    continue;
                s->images[img].descriptor_pointer_type = ins[1];
                STEREO_LOG(
                    "FS_DESCRIPTOR_POINTER_BIND image=%u runtimeArray=%u pointer=%u storage=%u",
                    s->images[img].id,
                    ins[3],
                    ins[1],
                    ins[2]);
            }
            for (uint32_t img = 0; img < s->n_img; ++img)
            {
                STEREO_LOG(
                    "FS_PTR_COMPARE "
                    "idx=%u "
                    "image=%u "
                    "sampled_type=%u "
                    "sampled_type_id=%u "
                    "ptrTarget=%u",
                    img,
                    s->images[img].id,
                    s->images[img].sampled_type,
                    s->images[img].sampled_type_id,
                    ins[3]);
                if (s->images[img].sampled_type_id == ins[3])
                {
                    s->images[img].pointer_type = ins[1];
                    STEREO_LOG(
                        "FS_POINTER_BIND "
                        "idx=%u "
                        "imageType=%u "
                        "sampledType=%u "
                        "pointerType=%u",
                        img,
                        s->images[img].id,
                        s->images[img].sampled_type,
                        ins[1]);
                    STEREO_LOG(
                        "FS_IMAGE_POINTER image=%u sampled=%u pointer=%u",
                        s->images[img].id,
                        s->images[img].sampled_type,
                        s->images[img].pointer_type);
                    break;
                }
            }
        }
        break;
    default:
        break;
    }
}
/*
 * Process OpDecorate instructions.
 *
 * Descriptor decorations may appear before the corresponding
 * OpVariable declaration, so we cache them here and apply them
 * later when the variable is encountered.
 *
 * Handles:
 *   - Location
 *   - BuiltIn ViewIndex
 *   - Descriptor Binding
 *   - Descriptor Set
 *
 * Keeping this separate from fs_prescan() is important because
 * future projection-matrix handling will also need clean access
 * to descriptor metadata without depending on scan order.
 */
static void
fs_process_decoration(
    FsScan *s,
    const uint32_t *ins,
    uint32_t wc)
{
    if (!s || !ins || wc < 4)
        return;

    uint32_t target     = ins[1];
    uint32_t decoration = ins[2];
    uint32_t value      = ins[3];

    if (target == 15)
    {
        STEREO_LOG(
            "FS_DECORATION_VAR15 decoration=%u value=%u",
            decoration,
            value);
    }

    if (decoration == SpvDecorationBuiltIn &&
        value == SpvBuiltInViewIndex)
    {
        s->vi_var_id = target;
        STEREO_LOG(
            "FS_VIEWINDEX_FOUND id=%u",
            target);
        return;
    }

    if (decoration == SpvDecorationLocation)
    {
        int index = fs_var_index(s, target);
        if (index >= 0)
        {
            s->vars[index].location = value;
            STEREO_LOG(
                "FS_LOCATION_APPLY var=%u location=%u",
                target,
                value);
        }
        return;
    }

    if (decoration != SpvDecorationBinding &&
        decoration != SpvDecorationDescriptorSet)
    {
        return;
    }

    int index = -1;
    for (uint32_t i = 0; i < s->n_dec; ++i)
    {
        if (s->decorations[i].target == target)
        {
            index = (int)i;
            break;
        }
    }

    if (index < 0)
    {
        if (s->n_dec >= FS_MAX_VARS)
        {
            STEREO_LOG(
                "FS_DECORATION_OVERFLOW target=%u",
                target);
            return;
        }

        index = (int)s->n_dec++;
        FsDecorationInfo *dec = &s->decorations[index];
        memset(dec, 0, sizeof(*dec));
        dec->target   = target;
        dec->set      = 0xffffffffu;
        dec->binding  = 0xffffffffu;
        dec->location = 0xffffffffu;
    }

    FsDecorationInfo *dec = &s->decorations[index];
    if (decoration == SpvDecorationBinding)
        dec->binding = value;
    else
        dec->set = value;

    int var_index = fs_var_index(s, target);
    if (var_index >= 0)
    {
        FsVariableInfo *var = &s->vars[var_index];
        if (decoration == SpvDecorationBinding)
            var->binding = value;
        else
            var->set = value;

        if (var->storage == SpvStorageClassUniform &&
            var->binding == 4u)
        {
            var->is_projection_ubo = true;
            STEREO_LOG(
                "FS_PROJECTION_UBO_DECORATED var=%u set=%u binding=%u",
                var->id,
                var->set,
                var->binding);
        }
    }
}
/*═══════════════════════════════════════════════════════════════════════
 * Pass 2: Descriptor variables and decorations.
 *
 * Decorations (Binding, DescriptorSet, BuiltIn, Location) may legally
 * appear either before or after OpVariable, so this pass maintains a
 * temporary decoration cache which is applied whenever the matching
 * variable declaration is encountered.
 *
 * This pass does NOT determine whether a descriptor is stereo.
 * That decision happens later after image ownership is known.
 *═══════════════════════════════════════════════════════════════════════*/
static void
fs_scan_variable_instruction(
    FsScan *s,
    const uint32_t *ins,
    uint32_t wc)
{
    if (!s || !ins || wc < 4)
        return;
    if (s->n_var >= FS_MAX_VARS)
    {
        STEREO_LOG(
            "FS_VAR_OVERFLOW id=%u",
            ins[2]);
        return;
    }
    FsVariableInfo *var = &s->vars[s->n_var++];
    memset(var, 0, sizeof(*var));
    var->id       = ins[2];
    var->type     = ins[1];
    var->storage  = ins[3];
    var->set      = 0xffffffffu;
    var->binding  = 0xffffffffu;
    var->location = 0xffffffffu;
    var->is_projection_ubo = false;
    /*
     * Decorations may legally appear before OpVariable.
     * Apply cached DescriptorSet, Binding, and Location values now.
     */
    for (uint32_t i = 0; i < s->n_dec; ++i)
    {
        FsDecorationInfo *dec = &s->decorations[i];
        if (dec->target != var->id)
            continue;
        if (dec->set != 0xffffffffu)
            var->set = dec->set;
        if (dec->binding != 0xffffffffu)
            var->binding = dec->binding;
        if (dec->location != 0xffffffffu)
            var->location = dec->location;
        STEREO_LOG(
            "FS_REGISTER_VAR "
            "id=%u "
            "type=%u "
            "storage=%u "
            "set=%u "
            "binding=%u",
            var->id,
            var->type,
            var->storage,
            var->set,
            var->binding);
    }
    STEREO_LOG(
        "FS_DESCRIPTOR_CREATE "
        "var=%u "
        "type=%u "
        "storage=%u "
        "set=%u "
        "binding=%u",
        var->id,
        var->type,
        var->storage,
        var->set,
        var->binding);
    STEREO_LOG(
        "FS_VAR_TYPE_LOOKUP "
        "var=%u "
        "type=%u",
        var->id,
        var->type);

    for (uint32_t ii = 0; ii < s->n_img; ++ii)
    {
        STEREO_LOG(
            "FS_IMAGE_TYPE "
            "idx=%u "
            "id=%u "
            "sampledType=%u "
            "arrayed=%u",
            ii,
            s->images[ii].id,
            s->images[ii].sampled_type,
            s->images[ii].arrayed);
    }
    if (var->storage == SpvStorageClassUniformConstant)
    {
        for (uint32_t ii = 0; ii < s->n_img; ++ii)
        {
            if (s->images[ii].id == var->type)
            {
                STEREO_LOG(
                    "FS_TYPE_IMAGE "
                    "var=%u "
                    "imageType=%u "
                    "sampledType=%u "
                    "dim=%u "
                    "arrayed=%u "
                    "set=%u "
                    "binding=%u",
                    var->id,
                    s->images[ii].id,
                    s->images[ii].sampled_type,
                    s->images[ii].dim,
                    s->images[ii].arrayed,
                    var->set,
                    var->binding);
                break;
            }
        }
    }
    if (var->storage == SpvStorageClassUniform &&
        var->binding == 4u)
    {
        var->is_projection_ubo = true;
        STEREO_LOG(
            "FS_PROJECTION_UBO var=%u type=%u set=%u binding=%u",
            var->id,
            var->type,
            var->set,
            var->binding);
    }
    if (var->id == 15)
    {
        STEREO_LOG(
            "FS_DEBUG_VAR15 type=%u storage=%u set=%u binding=%u location=%u",
            var->type,
            var->storage,
            var->set,
            var->binding,
            var->location);
    }
    if (var->storage == SpvStorageClassUniform ||
        var->storage == SpvStorageClassUniformConstant)
    {
        STEREO_LOG(
            "FS_DESCRIPTOR_VAR id=%u type=%u storage=%u set=%u binding=%u",
            var->id,
            var->type,
            var->storage,
            var->set,
            var->binding);
    }
}
/*
 * Register an OpVariable instruction.
 *
 * Variables are the bridge between:
 *
 *     sampled image objects
 *             |
 *             v
 *     descriptor variables
 *             |
 *             v
 *     descriptor set / binding
 *
 * Decorations may legally appear before OpVariable, so after
 * registering the variable we apply any cached metadata from
 * the decoration table.
 *
 * This function intentionally does NOT classify stereo resources.
 * Classification belongs later, after image provenance has been
 * resolved.
 */
static void
fs_scan_function_parameter(
    FsScan *s,
    const uint32_t *ins,
    uint32_t wc)
{
    if (wc < 3)
        return;
    if (!s->in_function)
    {
        STEREO_LOG(
            "FS_PARAM_OUTSIDE_FUNCTION id=%u",
            ins[2]);
        return;
    }
    if (s->n_param >= FS_MAX_PARAMS)
    {
        STEREO_LOG(
            "FS_PARAM_OVERFLOW id=%u",
            ins[2]);
        return;
    }
    uint32_t idx =
        s->n_param++;
    s->params[idx].id =
        ins[2];
    s->params[idx].type =
        ins[1];
    s->params[idx].function_id =
        s->current_function_id;
    s->params[idx].index =
        s->current_param_index;
    STEREO_LOG(
        "FS_PARAM_ADD function=%u index=%u id=%u type=%u",
        s->current_function_id,
        s->current_param_index,
        ins[2],
        ins[1]);
    /*
     * Parameters do not own descriptors directly.
     *
     * Example:
     *
     *   OpFunctionParameter %image %param
     *
     * The actual descriptor ownership is resolved later through:
     *
     *   OpFunctionCall arguments
     *          |
     *          v
     *   parameter id
     *          |
     *          v
     *   originating descriptor variable
     *
     * This deferred resolution is required for deferred renderers
     * where image sampling happens inside helper functions.
     */
    s->current_param_index++;
}
/*
 * Scan function structure.
 *
 * Responsibilities:
 *  - track current function
 *  - remember first function offset
 *  - record every function parameter
 *  - build lookup tables used later to resolve descriptor ownership
 *
 * This performs no image analysis; it only records function metadata.
 */
static void
fs_scan_function(
    FsScan *s,
    const uint32_t *ins,
    uint32_t wc)
{
    if (!s || !ins || wc < 3)
        return;
    uint32_t function_id =
        ins[2];
    /*
     * Track current function context while scanning.
     *
     * SPIR-V functions can contain parameters that appear before
     * the actual image operations using them.  We therefore record
     * function ownership first, then resolve argument forwarding
     * later in fs_fixup_function_parameters().
     */
    s->in_function = true;
    s->current_function_id = function_id;
    s->current_param_index = 0;
    if (s->n_function >= FS_MAX_FUNCTIONS)
    {
        STEREO_LOG(
            "FS_FUNCTION_OVERFLOW id=%u",
            function_id);
        return;
    }
    FsFunctionInfo *fn =
        &s->functions[s->n_function++];
    fn->id =
        function_id;
    fn->first_param =
        s->n_param;
    fn->type_id =
        (wc >= 5) ? ins[4] : 0;
    STEREO_LOG(
        "FS_FUNCTION_REGISTER id=%u index=%u firstParam=%u type=%u",
        function_id,
        s->n_function - 1,
        fn->first_param,
        fn->type_id);
    STEREO_LOG(
        "FS_FUNCTION_BEGIN id=%u",
        function_id);
}
/*
 * Track OpLoad instructions that produce image-related objects.
 *
 * SPIR-V image usage commonly looks like:
 *
 *     OpLoad          %image   %descriptor
 *     OpSampledImage  %sampled %image %sampler
 *     OpImageSample   ...
 *
 * We cannot classify the image immediately because:
 *
 *   - descriptor decorations may appear later
 *   - function parameters may hide the originating variable
 *   - image objects can be copied through intermediate IDs
 *
 * Therefore this function only records provenance.
 *
 * Later passes resolve:
 *   image ID -> descriptor variable -> set/binding
 */
static void
fs_scan_load_instruction(
    FsScan *s,
    const uint32_t *ins,
    uint32_t wc)
{
    if (!s || !ins || wc < 4)
        return;

    uint32_t result_type = ins[1];
    uint32_t result_id   = ins[2];
    uint32_t source_id   = ins[3];
    STEREO_LOG(
        "FS_LOAD_SOURCE result=%u variable=%u",
        ins[2],
        source_id);
    STEREO_LOG(
        "FS_LOAD_INPUT result=%u source=%u type=%u",
        result_id,
        source_id,
        result_type);
    uint32_t owner = 0;
    bool have_owner = fs_resolve_load_owner(s, source_id, &owner);

    if (!have_owner)
    {
        /*
         * The source may be a function parameter or another SSA value
         * that will be fixed up later.
         */
        owner = source_id;
        STEREO_LOG(
            "FS_LOAD_DEFERRED result=%u source=%u",
            result_id,
            source_id);
    }

    STEREO_LOG(
        "FS_LOAD_OWNER_FINAL result=%u source=%u owner=%u resolved=%u",
        result_id,
        source_id,
        owner,
        have_owner);
    int owner_var_index = fs_var_index(s, owner);
    bool from_projection_ubo =
        (owner_var_index >= 0 &&
         s->vars[owner_var_index].is_projection_ubo);

    bool image_related =
        fs_is_image_related_type(s, result_type);

    /*
     * Keep tracking normal image-related loads as before.
     * Also keep projection UBO loads even when they are not image-related,
     * because the FS uses them for convergence/projection reconstruction.
     */
    if (!image_related && !from_projection_ubo)
        return;

    if (s->n_load >= FS_MAX_LOADS)
    {
        STEREO_LOG(
            "FS_LOAD_OVERFLOW result=%u",
            result_id);
        return;
    }

    FsLoadInfo *li = &s->loads[s->n_load++];
    memset(li, 0, sizeof(*li));

    li->id            = result_id;
    li->source_id     = source_id;
    li->owner_var     = owner;
    li->binding       = 0xffffffffu;
    li->from_projection = from_projection_ubo;
    li->from_view       = false;

    if (owner_var_index >= 0)
    {
        li->binding = s->vars[owner_var_index].binding;
    }

    int src_var = fs_var_index(s, source_id);
    if (src_var >= 0)
    {
        STEREO_LOG(
            "FS_LOAD_SOURCE result=%u sourceVar=%u set=%u binding=%u type=%u proj=%u",
            result_id,
            source_id,
            s->vars[src_var].set,
            s->vars[src_var].binding,
            s->vars[src_var].type,
            li->from_projection);
    }
    else
    {
        STEREO_LOG(
            "FS_LOAD_SOURCE_UNKNOWN result=%u source=%u",
            result_id,
            source_id);
    }

    if (from_projection_ubo)
    {
        STEREO_LOG(
            "FS_PROJECTION_LOAD result=%u owner=%u set=%u binding=%u type=%u",
            result_id,
            owner,
            (owner_var_index >= 0) ? s->vars[owner_var_index].set : 0xffffffffu,
            (owner_var_index >= 0) ? s->vars[owner_var_index].binding : 0xffffffffu,
            (owner_var_index >= 0) ? s->vars[owner_var_index].type : 0xffffffffu);
    }

    STEREO_LOG(
        "FS_LOAD_REGISTER result=%u owner=%u type=%u proj=%u",
        result_id,
        owner,
        result_type,
        li->from_projection);
}
/*
 * Track OpFunctionCall relationships.
 *
 * SPIR-V functions make descriptor ownership difficult because
 * a sampled image may flow through parameters:
 *
 *   main()
 *      |
 *      | OpFunctionCall
 *      v
 *   helper(image)
 *      |
 *      | OpFunctionParameter
 *      v
 *   OpLoad
 *
 * During the first scan we do not yet know every parameter owner.
 *
 * Therefore this function records:
 *
 *   function ID
 *   argument index
 *   argument value
 *
 * Later fs_fixup_function_parameters() resolves:
 *
 *   parameter ID -> original descriptor variable
 *
 * This separation keeps resource classification independent
 * from SPIR-V function ordering.
 */
static void
fs_scan_function_call(
    FsScan *s,
    const uint32_t *ins,
    uint32_t wc)
{
    if (!s || !ins || wc < 4)
        return;
    uint32_t result_id =
        ins[2];
    uint32_t function_id =
        ins[3];
    uint32_t argument_count =
        wc - 4;
    STEREO_LOG(
        "FS_FUNCTION_CALL result=%u function=%u argc=%u",
        result_id,
        function_id,
        argument_count);
    for (uint32_t arg = 0;
         arg < argument_count;
         ++arg)
    {
        uint32_t value =
            ins[4 + arg];
        STEREO_LOG(
            "FS_FUNCTION_ARG index=%u value=%u",
            arg,
            value);
        if (s->n_call >= FS_MAX_CALLS)
        {
            STEREO_LOG(
                "FS_CALL_OVERFLOW function=%u arg=%u",
                function_id,
                arg);
            continue;
        }
        FsCallInfo *call =
            &s->calls[s->n_call++];
        memset(
            call,
            0,
            sizeof(*call));
        call->function_id =
            function_id;
        /*
         * During the first scan this is the argument position.
         * fs_fixup_function_parameters() converts it into the
         * real parameter ID after the function table is known.
         */
        call->parameter_index =
            arg;
        call->argument_var =
            value;
        call->parameter_id =
            0;
        STEREO_LOG(
            "FS_CALL_STORE function=%u argIndex=%u value=%u total=%u",
            function_id,
            arg,
            value,
            s->n_call);
    }
}
/*
 * Ownership propagation
 */
/*
 * Propagate descriptor ownership through image-producing instructions.
 *
 * Many deferred renderers perform chains such as:
 *
 *      OpLoad
 *          ↓
 *      OpImage
 *          ↓
 *      OpCopyObject
 *          ↓
 *      OpImageSample*
 *
 * Each intermediate SSA value must retain the descriptor ownership of the
 * original OpLoad so later sampling instructions can still recover the
 * descriptor binding.
 */
static void
fs_track_image_propagation(
    FsScan *s,
    const uint32_t *ins,
    uint32_t op,
    uint32_t wc)
{
    if (!s || wc < 4)
        return;
    bool propagate =
        (op == SpvOpImage) ||
        (op == SpvOpCopyObject);
    if (!propagate)
        return;
    uint32_t result_id = ins[2];
    uint32_t source_id = ins[3];
    int src =
        fs_find_load(
            s,
            source_id);
    if (src < 0)
    {
        return;
    }
    STEREO_LOG(
        "FS_PROP_IMAGE op=%s result=%u source=%u load=%d owner=%u binding=%u sourceOwner=%u",
        spv_op_name(op),
        result_id,
        source_id,
        src,
        s->loads[src].owner_var,
        s->loads[src].binding,
        s->loads[src].source_id);
    if (s->n_load >= FS_MAX_LOADS)
    {
        STEREO_LOG(
            "FS_PROP_OVERFLOW result=%u",
            result_id);
        return;
    }
    FsLoadInfo *dst =
        &s->loads[s->n_load++];
    *dst = s->loads[src];
    dst->id = result_id;
    STEREO_LOG(
        "FS_PROPAGATE op=%s src=%u dst=%u owner=%u source=%u binding=%u",
        spv_op_name(op),
        source_id,
        result_id,
        dst->owner_var,
        dst->source_id,
        dst->binding);
}
/*
 * Track OpSampledImage ownership.
 *
 * OpSampledImage combines:
 *
 *      image object
 *          +
 *      sampler object
 *
 * into a sampled-image object consumed by OpImageSample*.
 *
 * We only care about preserving the descriptor ownership of the image
 * object so later texture sampling instructions can still recover the
 * originating descriptor binding.
 */
static void
fs_track_sampled_image(
    FsScan *s,
    const uint32_t *ins,
    uint32_t wc)
{
    if (!s || wc < 5)
        return;
    /*
     * Ignore non-sampled-image result types.
     */
    if (!fs_id_in(
            s->si_ids,
            s->n_si,
            ins[1]))
    {
        STEREO_LOG(
            "FS_SAMPLED_IMAGE_SKIP resultType=%u result=%u image=%u sampler=%u n_si=%u",
            ins[1],
            (wc >= 3) ? ins[2] : 0,
            (wc >= 4) ? ins[3] : 0,
            (wc >= 5) ? ins[4] : 0,
            s->n_si);
        return;
    }
    uint32_t result_id  = ins[2];
    uint32_t image_id   = ins[3];
    uint32_t sampler_id = ins[4];
    int src =
        fs_find_load(
            s,
            image_id);
    if (src < 0)
    {
        STEREO_LOG(
            "FS_SAMPLED_IMAGE_NO_SOURCE result=%u image=%u sampler=%u",
            result_id,
            image_id,
            sampler_id);
        return;
    }
    if (s->n_load >= FS_MAX_LOADS)
    {
        STEREO_LOG(
            "FS_SAMPLED_IMAGE_OVERFLOW result=%u",
            result_id);
        return;
    }
    FsLoadInfo *dst =
        &s->loads[s->n_load++];
    *dst = s->loads[src];
    dst->id = result_id;
    STEREO_LOG(
        "FS_LOAD_REGISTER "
        "id=%u "
        "source=%u "
        "owner=%u "
        "binding=%u",
        dst->id,
        dst->source_id,
        dst->owner_var,
        dst->binding);
    STEREO_LOG(
        "FS_SAMPLED_IMAGE_REGISTER result=%u image=%u owner=%u binding=%u",
        result_id,
        image_id,
        dst->owner_var,
        dst->binding);
    STEREO_LOG(
        "FS_SAMPLED_IMAGE result=%u image=%u sampler=%u owner=%u source=%u",
        result_id,
        image_id,
        sampler_id,
        dst->owner_var,
        dst->source_id);
}
/*
 * Scan image sampling/fetch/read/write instructions.
 *
 * At this point we do not modify these instructions. The goal is to:
 *
 *   • determine which descriptor is being sampled
 *   • log the descriptor binding
 *   • verify ownership propagation worked correctly
 *
 * The actual SPIR-V rewriting happens later in the patch pass.
 */
static void
fs_scan_image_operation(
    FsScan *s,
    const uint32_t *ins,
    uint32_t op,
    uint32_t wc)
{
    STEREO_LOG(
        "FS_IMAGE_SCAN op=%s imageOperand=%u resultType=%u result=%u",
        spv_op_name(op),
        (wc >= 4) ? ins[3] : 0,
        (wc >= 2) ? ins[1] : 0,
        (wc >= 3) ? ins[2] : 0);
    if (!s || wc < 5)
        return;
    switch (op)
    {
    case SpvOpImageSampleImplicitLod:
    case SpvOpImageSampleExplicitLod:
    case SpvOpImageSampleDrefImplicitLod:
    case SpvOpImageSampleDrefExplicitLod:
    case SpvOpImageFetch:
    case SpvOpImageRead:
    case SpvOpImageWrite:
    case SpvOpImageTexelPointer:
        STEREO_LOG(
            "FS_IMAGE_WRITE image=%u value=%u",
            ins[3],
            ins[4]);
        break;
    default:
        return;
    }
    uint32_t image_id = ins[3];
    int load =
        fs_find_load(
            s,
            image_id);
    if (load < 0)
    {
        STEREO_LOG(
            "FS_IMAGE_NO_LOAD image=%u op=%s",
            image_id,
            spv_op_name(op));
        return;
    }
    FsLoadInfo *li =
        &s->loads[load];
    if (li->owner_var == 0)
    {
        STEREO_LOG(
            "FS_IMAGE_UNRESOLVED image=%u source=%u",
            image_id,
            li->source_id);
        return;
    }
    int var =
        fs_var_index(
            s,
            li->owner_var);
    if (var < 0)
    {
        STEREO_LOG(
            "FS_IMAGE_OWNER_UNKNOWN owner=%u",
            li->owner_var);
        return;
    }
    bool stereo =
        fs_binding_is_stereo_attachment(
            s,
            li->owner_var);
    STEREO_LOG(
        "FS_SAMPLE_CLASSIFIED image=%u owner=%u binding=%u stereo=%u op=%s",
        image_id,
        li->owner_var,
        s->vars[var].binding,
        stereo,
        spv_op_name(op));
    li->binding =
        s->vars[var].binding;
    STEREO_LOG(
        "FS_IMAGE_SAMPLE op=%s image=%u owner=%u set=%u binding=%u stereo=%u proj=%u view=%u",
        spv_op_name(op),
        image_id,
        li->owner_var,
        s->vars[var].set,
        s->vars[var].binding,
        stereo,
        li->from_projection,
        li->from_view);
    if (stereo)
    {
        STEREO_LOG(
            "FS_STEREO_RESOURCE image=%u binding=%u proj=%u",
            image_id,
            s->vars[var].binding,
            li->from_projection);
    }
    STEREO_LOG(
        "FS_IMAGE_OWNER image=%u owner=%u",
        (wc >= 4) ? ins[3] : 0,
        li->owner_var);
}
/*
 * Instruction dispatchers
 * ----------------------
 * Module traversal lives here. The individual semantic handlers above should
 * never walk the SPIR-V stream themselves.
 */
/*
 * Scan one SPIR-V instruction.
 *
 * This dispatcher performs the semantic analysis pass used by the
 * fullscreen-fragment patcher. Each instruction category is handled by a
 * dedicated helper so fs_prescan() only performs module traversal.
 *
 * No SPIR-V is modified here; this pass only records metadata needed by the
 * later patching phase.
 */
static void
fs_scan_instruction(
    FsScan *s,
    const uint32_t *ins,
    uint32_t op,
    uint32_t wc)
{
    STEREO_LOG(
        "FS_SCAN_STATE_BEGIN op=%s n_img=%u",
        spv_op_name(op),
        s ? s->n_img : 999u);
    if (!s || !ins)
        return;
    STEREO_LOG(
        "FS_SCAN op=%s(%u) wc=%u n_img=%u",
        spv_op_name(op),
        op,
        wc,
        s->n_img);
    /*
     * Diagnostic: log every image operation encountered during
     * the prescan so we know exactly which SPIR-V instructions
     * this shader uses for MSAA resolve/final composition.
     */
    switch (op)
    {
    case SpvOpImageSampleImplicitLod:
    case SpvOpImageSampleExplicitLod:
    case SpvOpImageSampleDrefImplicitLod:
    case SpvOpImageSampleDrefExplicitLod:
    case SpvOpImageFetch:
    case SpvOpImageRead:
    case SpvOpImageWrite:
    case SpvOpImageQuerySizeLod:
        STEREO_LOG(
            "FS_IMAGE_OP opcode=%u (%s) wc=%u result=%u image=%u",
            op,
            spv_op_name(op),
            wc,
            (wc >= 3) ? ins[2] : 0,
            (wc >= 4) ? ins[3] : 0);
        break;
    default:
        break;
    }
    switch (op)
    {
    /*
     * Type declarations.
     *
     * These must be scanned before variables because
     * later resource classification depends on knowing
     * image/sampled-image relationships.
     */
    case SpvOpTypeFloat:
    case SpvOpTypeInt:
    case SpvOpTypeVector:
    case SpvOpTypeImage:
    case SpvOpTypeSampledImage:
    case SpvOpTypeRuntimeArray:
    case SpvOpTypePointer:
        fs_scan_type_instruction(
            s,
            ins,
            op,
            wc);
        STEREO_LOG(
            "FS_AFTER_TYPE op=%s n_img=%u",
            spv_op_name(op),
            s->n_img);
        STEREO_LOG(
            "FS_SCAN_STATE_END op=%s n_img=%u",
            spv_op_name(op),
            s->n_img);
        break;
    /*
     * Decorations may appear before OpVariable.
     *
     * Cache them first and apply them when the variable
     * is encountered.
     */
    case SpvOpDecorate:
        fs_process_decoration(
            s,
            ins,
            wc);
        break;
    /*
     * Descriptor/resource declarations.
     */
    case SpvOpVariable:
        fs_scan_variable_instruction(
            s,
            ins,
            wc);
        break;
    /*
     * Function metadata.
     */
    case SpvOpFunction:
        fs_scan_function(
            s,
            ins,
            wc);
        break;
    case SpvOpFunctionParameter:
        fs_scan_function_parameter(
            s,
            ins,
            wc);
        break;
    case SpvOpFunctionEnd:
        s->in_function = false;
        s->current_function_id = 0;
        s->current_param_index = 0;
        STEREO_LOG(
            "FS_FUNCTION_END");
        break;
    case SpvOpFunctionCall:
        STEREO_LOG(
            "FS_FUNCTION_CALL wc=%u resultType=%u result=%u function=%u",
            wc,
            wc > 1 ? ins[1] : 0,
            wc > 2 ? ins[2] : 0,
            wc > 3 ? ins[3] : 0);
        fs_scan_function_call(
            s,
            ins,
            wc);
        break;
    /*
     * Resource ownership tracking.
     *
     * Keep SSA ownership for:
     *  - direct loads
     *  - pointer arithmetic / access chains
     *  - simple forwarding ops
     *
     * This is required so a later OpLoad from an access chain can still
     * be traced back to the originating uniform variable.
     */
    case SpvOpAccessChain:
    case SpvOpInBoundsAccessChain:
    case SpvOpPtrAccessChain:
    {
        if (wc >= 4)
        {
            uint32_t result_id = ins[2];
            uint32_t base_id   = ins[3];
            uint32_t owner     = base_id;
            if (!fs_resolve_load_owner(s, base_id, &owner))
            {
                if (fs_var_index(s, base_id) >= 0)
                    owner = base_id;
            }
            STEREO_LOG(
                "FS_LOAD_RECORD "
                "op=%s "
                "result=%u "
                "owner=%u",
                spv_op_name(op),
                result_id,
                owner);
            fs_add_load_mapping(s, result_id, owner);
            STEREO_LOG(
                "FS_CHAIN result=%u base=%u owner=%u op=%s",
                result_id,
                base_id,
                owner,
                spv_op_name(op));
        }
        break;
    }
    case SpvOpCopyObject:
    case SpvOpBitcast:
    {
        if (wc >= 4)
        {
            uint32_t result_id = ins[2];
            STEREO_LOG(
                "FS_COPY_OBJECT "
                "result=%u "
                "src=%u "
                "type=%u",
                result_id,
                ins[3],
                ins[1]);
            uint32_t source_id = ins[3];
            uint32_t owner     = source_id;
            if (!fs_resolve_load_owner(s, source_id, &owner))
            {
                if (fs_var_index(s, source_id) >= 0)
                    owner = source_id;
            }
            STEREO_LOG(
                "FS_LOAD_RECORD "
                "op=%s "
                "result=%u "
                "owner=%u",
                spv_op_name(op),
                result_id,
                owner);
            fs_add_load_mapping(s, result_id, owner);
            STEREO_LOG(
                "FS_PROPAGATE_OBJECT op=%s src=%u dst=%u owner=%u",
                spv_op_name(op),
                source_id,
                result_id,
                owner);
        }
        break;
    }
    case SpvOpCompositeExtract:
    {
        if (wc >= 5)
        {
            uint32_t result_id = ins[2];
            uint32_t source_id = ins[3];
            uint32_t owner     = source_id;
            if (!fs_resolve_load_owner(s, source_id, &owner))
            {
                if (fs_var_index(s, source_id) >= 0)
                    owner = source_id;
            }
            STEREO_LOG(
                "FS_LOAD_RECORD "
                "op=%s "
                "result=%u "
                "owner=%u",
                spv_op_name(op),
                result_id,
                owner);
            fs_add_load_mapping(s, result_id, owner);
        }
        break;
    }
    case SpvOpVectorShuffle:
    {
        if (wc >= 6)
        {
            uint32_t result_id = ins[2];
            uint32_t source_id = ins[3];
            uint32_t owner     = source_id;
            if (!fs_resolve_load_owner(s, source_id, &owner))
            {
                if (fs_var_index(s, source_id) >= 0)
                    owner = source_id;
            }
            STEREO_LOG(
                "FS_LOAD_RECORD "
                "op=%s "
                "result=%u "
                "owner=%u",
                spv_op_name(op),
                result_id,
                owner);
            fs_add_load_mapping(s, result_id, owner);
        }
        break;
    }
    case SpvOpLoad:
    {
        if (wc >= 4)
        {
            STEREO_LOG(
                "FS_LOAD_SCAN "
                "result=%u "
                "ptr=%u "
                "type=%u",
                ins[2],
                ins[3],
                ins[1]);
        }
        fs_scan_load_instruction(
            s,
            ins,
            wc);
        break;
    }
    case SpvOpSampledImage:
    {
        STEREO_LOG(
            "FS_ENTER_TRACK_SAMPLED resultType=%u result=%u image=%u sampler=%u",
            (wc >= 2) ? ins[1] : 0,
            (wc >= 3) ? ins[2] : 0,
            (wc >= 4) ? ins[3] : 0,
            (wc >= 5) ? ins[4] : 0);
        STEREO_LOG(
            "FS_INPUT_OPSAMPLEDIMAGE "
            "result=%u "
            "type=%u "
            "image=%u "
            "sampler=%u",
            (wc >= 3) ? ins[2] : 0,
            (wc >= 2) ? ins[1] : 0,
            (wc >= 4) ? ins[3] : 0,
            (wc >= 5) ? ins[4] : 0);
        if (wc >= 5)
        {
            STEREO_LOG(
                "FS_SAMPLED_IMAGE_OP resultType=%u result=%u image=%u sampler=%u",
                ins[1],
                ins[2],
                ins[3],
                ins[4]);
            int src = fs_find_load(s, ins[3]);
            STEREO_LOG(
                "FS_SAMPLED_IMAGE_LOOKUP image=%u load=%d",
                ins[3],
                src);
        }
        fs_track_sampled_image(
            s,
            ins,
            wc);
        break;
    }
    case SpvOpImage:
        fs_track_image_propagation(
            s,
            ins,
            op,
            wc);
        break;
    /*
     * Final image consumers.
     *
     * This is where depth/normal attachment analysis
     * will eventually feed projection correction.
     */
    case SpvOpImageSampleDrefExplicitLod:
    case SpvOpImageFetch:
    case SpvOpImageRead:
    case SpvOpImageWrite:
    case SpvOpImageTexelPointer:
    case SpvOpImageQuerySizeLod:
        fs_scan_image_operation(
            s,
            ins,
            op,
            wc);
        break;
    default:
        break;
    }
}
/*
 * fs_prescan()
 *
 * High-level SPIR-V prescan dispatcher.
 *
 * The old implementation mixed:
 *
 *   - type discovery
 *   - descriptor tracking
 *   - function analysis
 *   - image ownership propagation
 *   - debug tracing
 *
 * in one large loop.
 *
 * This wrapper keeps the scan order explicit while allowing each
 * analysis stage to remain independently debuggable.
 *
 * Scan order matters:
 *
 *  1. Types must be known before variables can be classified.
 *  2. Decorations may appear before OpVariable, so they are cached.
 *  3. Variables establish descriptor ownership.
 *  4. Function parameters/calls are collected.
 *  5. Loads and image operations propagate ownership.
 *  6. Post-pass fixups resolve deferred relationships.
 */
static void
fs_fixup_function_parameters(
    FsScan *s);
static void
fs_dump_scan_summary(
    const FsScan *s);
static void
fs_prescan(
    FsScan *s,
    const uint32_t *w,
    size_t c)
{
    STEREO_LOG("FS_PRESCAN_ENTER");
    if (!s || !w || c < 5)
    {
        STEREO_LOG(
            "FS_PRESCAN_ABORT s=%p w=%p size=%zu",
            s,
            w,
            c);
        return;
    }
    memset(
        s,
        0,
        sizeof(*s));
    STEREO_LOG(
        "FS_PRESCAN_MODULE ptr=%p bound=%u words=%zu",
        (void *)w,
        w[3],
        c);
    /*
     * SPIR-V module layout:
     *
     *   [0] Magic
     *   [1] Version
     *   [2] Generator
     *   [3] Bound
     *   [4] Schema
     *
     * Instructions begin at word 5.
     */
    for (size_t i = 5; i < c;)
    {
        uint32_t word =
            w[i];
        uint32_t op =
            word & 0xffffu;
        uint32_t wc =
            word >> 16;
        if (wc == 0 ||
            i + wc > c)
        {
            STEREO_LOG(
                "FS_INVALID_INSTRUCTION offset=%zu wc=%u size=%zu",
                i,
                wc,
                c);
            break;
        }
        fs_scan_instruction(
            s,
            &w[i],
            op,
            wc);
        i += wc;
    }
    STEREO_LOG(
        "FS_PRESCAN_SCAN_DONE loads=%u calls=%u params=%u",
        s->n_load,
        s->n_call,
        s->n_param);
    /*
     * Resolve deferred parameter ownership.
     */
    fs_fixup_function_parameters(
        s);
    STEREO_LOG(
        "FS_PARAM_STATE params=%u calls=%u",
        s->n_param,
        s->n_call);
    
    for (uint32_t p = 0; p < s->n_param; ++p)
    {
        STEREO_LOG(
            "FS_PARAM id=%u index=%u",
            s->params[p].id,
            p);
    }
    for (uint32_t cidx = 0; cidx < s->n_call; ++cidx)
    {
        STEREO_LOG(
            "FS_CALL param=%u arg=%u",
            s->calls[cidx].parameter_id,
            s->calls[cidx].argument_var);
    }
    STEREO_LOG(
        "FS_PRESCAN_AFTER_FIXUP loads=%u calls=%u params=%u",
        s->n_load,
        s->n_call,
        s->n_param);
    /*
     * Rewrite loads that still reference function parameter IDs
     * to the caller's descriptor variable.
     */
    for (uint32_t l = 0; l < s->n_load; ++l)
    {
        FsLoadInfo *load =
            &s->loads[l];
        STEREO_LOG(
            "FS_LOAD_CHECK load=%u owner=%u",
            load->id,
            load->owner_var);
        for (uint32_t cidx = 0;
             cidx < s->n_call;
             ++cidx)
        {
            FsCallInfo *call =
                &s->calls[cidx];
            STEREO_LOG(
                "FS_CALL_CHECK param=%u arg=%u",
                call->parameter_id,
                call->argument_var);
            if (load->owner_var ==
                call->parameter_id)
            {
                STEREO_LOG(
                    "FS_LOAD_FINAL_RESOLVE load=%u param=%u owner=%u",
                    load->id,
                    load->owner_var,
                    call->argument_var);
                STEREO_LOG(
                    "FS_LOAD_RESOLVED load=%u owner=%u",
                    load->id,
                    call->argument_var);
                load->owner_var =
                    call->argument_var;
                break;
            }
        }
    }
    /*
     * Dump the final ownership graph after fixups.
     */
    fs_dump_scan_summary(s);
    FsImageInfo original_images[FS_MAX_IMG];
    uint32_t original_count = s->n_img;
    STEREO_LOG(
        "FS_IMAGE_REBUILD original=%u",
        original_count);
    memcpy(original_images, s->images,
           original_count * sizeof(FsImageInfo));
    s->n_img = 0;
    for (uint32_t img = 0; img < original_count; ++img)
    {
        const FsImageInfo *src = &original_images[img];
        bool found = false;
        for (uint32_t v = 0; v < s->n_var; ++v)
        {
            uint32_t var_image_type =
                fs_descriptor_image_type(w, c, s->vars[v].type);
            STEREO_LOG(
                "FS_IMAGE_OWNER_TEST image=%u var=%u varType=%u pointerType=%u descriptorPointerType=%u sampledType=%u resolvedImage=%u",
                src->id,
                s->vars[v].id,
                s->vars[v].type,
                src->pointer_type,
                src->descriptor_pointer_type,
                src->sampled_type_id,
                var_image_type);
            if (var_image_type == src->id)
            {
                if (s->n_img >= FS_MAX_IMG)
                    break;
                FsImageInfo *dst = &s->images[s->n_img++];
                *dst = *src;
                dst->replacement_type = 0;
                dst->replacement_pointer_type = 0;
                dst->replacement_sampled_type = 0;
                dst->replacement_runtime_array_type = 0;
                dst->replacement_descriptor_pointer_type = 0;
                dst->owner_var = s->vars[v].id;
                dst->binding   = s->vars[v].binding;
                dst->set       = s->vars[v].set;
                STEREO_LOG(
                    "FS_IMAGE_OWNER_CLASSIFY image=%u owner=%u set=%u binding=%u dim=%u arrayed=%u",
                    dst->id,
                    dst->owner_var,
                    dst->set,
                    dst->binding,
                    dst->dim,
                    dst->arrayed);
                dst->stereo =
                    fs_binding_is_stereo_attachment(
                        s,
                        dst->owner_var);
                STEREO_LOG(
                    "FS_DUP_IMAGE idx=%u image=%u owner=%u binding=%u stereo=%u",
                    s->n_img - 1,
                    dst->id,
                    dst->owner_var,
                    dst->binding,
                    dst->stereo);
                found = true;
            }
        }
        if (!found)
        {
            if (s->n_img >= FS_MAX_IMG)
                break;
            FsImageInfo *dst = &s->images[s->n_img++];
            *dst = *src;
            dst->replacement_type = 0;
            dst->replacement_pointer_type = 0;
            dst->replacement_sampled_type = 0;
            dst->replacement_runtime_array_type = 0;
            dst->replacement_descriptor_pointer_type = 0;
            dst->owner_var = UINT32_MAX;
            dst->binding   = UINT32_MAX;
            dst->set       = UINT32_MAX;
        }
    }
    for (uint32_t l = 0; l < s->n_load; ++l)
    {
        const FsLoadInfo *load = &s->loads[l];
        int vi = fs_var_index(s, load->owner_var);
        STEREO_LOG(
            "FS_FINAL_LOAD load=%u owner=%u set=%u binding=%u storage=%u type=%u",
            load->id,
            load->owner_var,
            (vi >= 0) ? s->vars[vi].set : 0xffffffffu,
            (vi >= 0) ? s->vars[vi].binding : 0xffffffffu,
            (vi >= 0) ? s->vars[vi].storage : 0xffffffffu,
            (vi >= 0) ? s->vars[vi].type : 0xffffffffu);
    }
    for (uint32_t v = 0; v < s->n_var; ++v)
    {
        if (s->vars[v].id == 15)
        {
            STEREO_LOG(
                "FS_VAR15_FINAL type=%u storage=%u set=%u binding=%u",
                s->vars[v].type,
                s->vars[v].storage,
                s->vars[v].set,
                s->vars[v].binding);
        }
    }
    for (uint32_t i = 0; i < s->n_img; ++i)
    {
        STEREO_LOG(
            "FS_IMAGE_FINAL idx=%u id=%u sampledImage=%u owner=%u binding=%u",
            i,
            s->images[i].id,
            s->images[i].sampled_type,
            s->images[i].owner_var,
            s->images[i].binding);
    }
    STEREO_LOG(
        "FS_PRESCAN_EXIT");
}

static bool
stereo_fs_uses_stereo_dref_sample(
    const uint32_t *w,
    size_t words)
{
    if (!w || words < 5 || w[0] != SPIRV_MAGIC)
        return false;
    FsScan s;
    fs_prescan(&s, w, words);
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffffu;
        if (!wc || i + wc > words)
            break;
        if (wc >= 5 &&
            (op == SpvOpImageSampleDrefImplicitLod ||
             op == SpvOpImageSampleDrefExplicitLod ||
             op == SpvOpImageSampleProjDrefImplicitLod ||
             op == SpvOpImageSampleProjDrefExplicitLod ||
             op == SpvOpImageDrefGather))
        {
            int load = fs_find_load(&s, w[i + 3]);
            uint32_t descriptor_var =
                (load >= 0) ? s.loads[load].owner_var : 0;
            bool stereo = descriptor_var &&
                fs_binding_is_stereo_attachment(&s, descriptor_var);
            int vi = fs_var_index(&s, descriptor_var);
            STEREO_LOG(
                "FS_DREF_CLASSIFY opcode=%u sampledImage=%u descriptor=%u set=%u binding=%u stereo=%u",
                op,
                w[i + 3],
                descriptor_var,
                vi >= 0 ? s.vars[vi].set : 0xffffffffu,
                vi >= 0 ? s.vars[vi].binding : 0xffffffffu,
                stereo);
            if (stereo)
                return true;
        }
        i += wc;
    }
    return false;
}

/*
 * fs_prescan_module()
 *
 * Entry point for fragment shader analysis.
 *
 * Responsibilities:
 *
 *   - initialize FsScan state
 *   - perform the SPIR-V instruction scan
 *   - resolve deferred relationships
 *   - emit final diagnostics
 *
 * Keeping this wrapper separate from fs_prescan() allows future
 * multi-pass analysis:
 *
 *   Pass 1:
 *       structural discovery
 *
 *   Pass 2:
 *       descriptor/image provenance
 *
 *   Pass 3:
 *       projection/depth-space classification
 *
 * The future projection-matrix system will use this separation to
 * determine whether a shader samples:
 *
 *   - camera-space data
 *   - screen-space buffers
 *   - depth reconstructed positions
 *   - lighting/deferred intermediates
 */
static bool
fs_prescan_module(
    FsScan *s,
    const uint32_t *w,
    size_t c)
{
    if (!s || !w || c < 5)
    {
        STEREO_LOG(
            "FS_PRESCAN_INVALID_MODULE");
        return false;
    }
    fs_prescan(
        s,
        w,
        c);
    if (s->n_var == 0 &&
        s->n_img == 0 &&
        s->n_load == 0)
    {
        STEREO_LOG(
            "FS_PRESCAN_EMPTY_MODULE");
    }
    STEREO_LOG(
        "FS_PRESCAN_COMPLETE vars=%u images=%u loads=%u functions=%u calls=%u",
        s->n_var,
        s->n_img,
        s->n_load,
        s->n_function,
        s->n_call);
    return true;
}
/*
 * Post-processing
 */
/*
 * Resolve descriptor ownership across function calls.
 *
 * During the initial scan we only know:
 *
 *     caller argument #0  ---> descriptor variable
 *
 * Later, after every function has been scanned, we know:
 *
 *     function parameter ID corresponding to argument #0
 *
 * This pass joins those two pieces of information so image loads
 * performed inside helper functions still resolve back to the
 * original descriptor variable.
 *
 * Before:
 *
 *      load_vars[] --> parameter ID
 *
 * After:
 *
 *      load_vars[] --> descriptor variable
 *
 * This is required because many deferred renderers wrap depth,
 * normal and SSAO sampling inside helper functions.
 */
static void
fs_fixup_function_parameters(
    FsScan *s)
{
    if (!s)
        return;
    /*
     * Resolve parameter ids for every call.
     */
    for (uint32_t i = 0; i < s->n_call; ++i)
    {
        FsCallInfo *call =
            &s->calls[i];
        int fn =
            fs_find_function(
                s,
                call->function_id);
        if (fn < 0)
            continue;
        FsFunctionInfo *func =
            &s->functions[fn];
        uint32_t param_index =
            func->first_param +
            call->parameter_index;
        if (param_index >= s->n_param)
            continue;
        call->parameter_id =
            s->params[param_index].id;
        STEREO_LOG(
            "FS_CALL_PARAMETER function=%u param=%u arg=%u",
            call->function_id,
            call->parameter_id,
            call->argument_var);
    }
    /*
     * Resolve deferred ownership.
     *
     * owner_var currently contains the parameter SSA id
     * recorded during OpLoad.
     */
    for (uint32_t i = 0; i < s->n_load; ++i)
    {
        FsLoadInfo *load =
            &s->loads[i];
        int p =
            fs_find_parameter(
                s,
                load->owner_var);
        if (p < 0)
            continue;
        FsParameterInfo *param =
            &s->params[p];
        bool resolved = false;
        for (uint32_t c = 0; c < s->n_call; ++c)
        {
            FsCallInfo *call =
                &s->calls[c];
            if (call->function_id !=
                param->function_id)
                continue;
            if (call->parameter_id !=
                param->id)
                continue;
            load->owner_var =
                call->argument_var;
            resolved = true;
            STEREO_LOG(
                "FS_LOAD_FIXUP load=%u owner=%u",
                load->id,
                load->owner_var);
            break;
        }
        if (!resolved)
        {
            STEREO_LOG(
                "FS_LOAD_FIXUP_FAILED load=%u param=%u",
                load->id,
                param->id);
        }
    }
    uint32_t unresolved = 0;
    for (uint32_t i = 0; i < s->n_load; ++i)
    {
        int var =
            fs_var_index(
                s,
                s->loads[i].owner_var);
        if (var < 0)
            ++unresolved;
    }
    STEREO_LOG(
        "FS_FIXUP_COMPLETE loads=%u unresolved=%u",
        s->n_load,
        unresolved);
}
/*
 * Dump the final prescan state.
 *
 * This is called after all instruction scanning and ownership
 * fixups have completed. At this point every descriptor,
 * function parameter and image load should have been resolved
 * to its originating descriptor variable.
 *
 * These logs are invaluable when diagnosing why a sampled image
 * was (or was not) classified as a stereo attachment.
 */
static void
fs_dump_scan_summary(
    const FsScan *s)
{
    if (!s)
        return;
    STEREO_LOG(
        "========== FS PRESCAN SUMMARY ==========");
    STEREO_LOG(
        "Images=%u SampledImages=%u Variables=%u Loads=%u Params=%u Functions=%u Calls=%u",
        s->n_img,
        s->n_si,
        s->n_var,
        s->n_load,
        s->n_param,
        s->n_function,
        s->n_call);
    /*
     * Image types
     */
    for (uint32_t i = 0; i < s->n_img; ++i)
    {
        const FsImageInfo *img =
            &s->images[i];
        STEREO_LOG(
            "FS_IMAGE_FINAL id=%u depth=%u arrayed=%u patchable=%u",
            img->id,
            img->depth,
            img->arrayed,
            img->patchable);
    }
    /*
     * Variables
     */
    for (uint32_t i = 0; i < s->n_var; ++i)
    {
        const FsVariableInfo *v =
            &s->vars[i];
        STEREO_LOG(
            "FS_VAR_FINAL id=%u type=%u storage=%u set=%u binding=%u location=%u",
            v->id,
            v->type,
            v->storage,
            v->set,
            v->binding,
            v->location);
    }
    /*
     * Decorations
     */
    for (uint32_t i = 0; i < s->n_dec; ++i)
    {
        const FsDecorationInfo *d =
            &s->decorations[i];
        STEREO_LOG(
            "FS_DEC target=%u set=%u binding=%u",
            d->target,
            d->set,
            d->binding);
    }
    /*
     * Functions
     */
    for (uint32_t i = 0; i < s->n_function; ++i)
    {
        const FsFunctionInfo *fn =
            &s->functions[i];
        STEREO_LOG(
            "FS_FUNCTION id=%u firstParam=%u",
            fn->id,
            fn->first_param);
    }
    /*
     * Parameters
     */
    for (uint32_t i = 0; i < s->n_param; ++i)
    {
        const FsParameterInfo *p =
            &s->params[i];
        STEREO_LOG(
            "FS_PARAM id=%u function=%u index=%u",
            p->id,
            p->function_id,
            p->index);
    }
    /*
     * Loads
     */
    for (uint32_t i = 0; i < s->n_load; ++i)
    {
        const FsLoadInfo *load =
            &s->loads[i];
        int var =
            fs_var_index(
                s,
                load->owner_var);
        if (var >= 0)
        {
            STEREO_LOG(
                "FS_LOAD_FINAL id=%u source=%u owner=%u set=%u binding=%u storage=%u",
                load->id,
                load->source_id,
                load->owner_var,
                s->vars[var].set,
                s->vars[var].binding,
                s->vars[var].storage);
        }
        else
        {
            STEREO_LOG(
                "FS_LOAD_FINAL id=%u source=%u owner=%u (unresolved)",
                load->id,
                load->source_id,
                load->owner_var);
        }
    }
    /*
     * Calls
     */
    for (uint32_t i = 0; i < s->n_call; ++i)
    {
        const FsCallInfo *call =
            &s->calls[i];
        STEREO_LOG(
            "FS_CALL_FINAL function=%u parameter=%u argument=%u",
            call->function_id,
            call->parameter_id,
            call->argument_var);
    }
    STEREO_LOG(
        "========================================");
}

static uint32_t
fs_count_patches(
    const FsScan *s,
    const uint32_t *w,
    size_t c)
{
    uint32_t count = 0;
    bool in_func = false;
    for (size_t i = 5; i < c;)
    {
        uint32_t op = w[i] & 0xffffu;
        uint32_t wc = w[i] >> 16;
        if (!wc || i + wc > c)
            break;
        if (op == SpvOpFunction)
            in_func = true;
        /*
         * Image sampling instructions.
         */
        if (in_func &&
            wc >= 5 &&
            (op == SpvOpImageSampleImplicitLod ||
             op == SpvOpImageSampleExplicitLod ||
             op == SpvOpImageSampleDrefImplicitLod ||
             op == SpvOpImageSampleDrefExplicitLod))
        {
            if (fs_find_load(s, w[i + 3]) >= 0)
            {
                STEREO_LOG(
                    "FS_PATCH_COUNTER sample image=%u result=%u coord=%u total=%u",
                    w[i + 3],
                    w[i + 2],
                    w[i + 4],
                    count + 1);
                ++count;
            }
        }
        /*
         * ImageFetch
         */
        if (in_func &&
            op == SpvOpImageFetch &&
            wc >= 5)
        {
            uint32_t descriptor_var = 0;
            int load =
                fs_find_load(
                    s,
                    w[i + 3]);
            if (load >= 0)
                descriptor_var =
                    s->loads[load].owner_var;
            if (descriptor_var == 0)
            {
                STEREO_LOG(
                    "FS_FETCH_NO_DESCRIPTOR image=%u",
                    w[i + 3]);
            }
            STEREO_LOG(
                "FS_FETCH_CLASSIFY image=%u descriptor=%u",
                w[i + 3],
                descriptor_var);
            if (fs_should_patch_sample(s, hash_spv(w, c), descriptor_var))
            {
                uint32_t binding = 0xffffffffu;
                int var =
                    fs_var_index(
                        s,
                        descriptor_var);
                if (var >= 0)
                    binding =
                        s->vars[var].binding;
                STEREO_LOG(
                    "FS_SAMPLE_PATCH_APPLY descriptor=%u binding=%u",
                    descriptor_var,
                    binding);
                STEREO_LOG(
                    "FS_PATCH_COUNTER fetch image=%u result=%u coord=%u total=%u",
                    w[i + 3],
                    w[i + 2],
                    w[i + 4],
                    count + 1);
                ++count;
            }
        }
        i += wc;
    }
    return count;
}

static int
fs_image_index(
    const FsScan *s,
    uint32_t id)
{
    if (!s)
        return -1;

    for (uint32_t i = 0; i < s->n_img; ++i)
    {
        if (s->images[i].id == id)
            return (int)i;
    }

    return -1;
}

static bool
fs_type_is_input_attachment(
    const FsScan *s,
    uint32_t type)
{
    if (!s)
        return false;

    for (uint32_t i = 0; i < s->n_var; ++i)
    {
        if (s->vars[i].type == type &&
            s->vars[i].storage ==
                SpvStorageClassInput)
        {
            return true;
        }
    }

    return false;
}

bool spirv_patch_stereo_fs(
    const uint32_t *in, size_t in_c,
    uint32_t **out, size_t *out_c)
{
    STEREO_LOG("CALLED spirv_patch_stereo_fs");
    if (!in || in_c < 5 || in[0] != SPIRV_MAGIC) return false;
    STEREO_LOG(
        "FS_PATCH_ENTER hash=%016llx words=%zu",
        (unsigned long long)hash_spv(in, in_c),
        in_c);
    uint64_t h = hash_spv(in, in_c);
    STEREO_LOG(
        "FS_PATCH_MODULE hash=%016llx words=%zu",
        (unsigned long long)h,
        in_c);
    FsScan s;
    fs_prescan(&s, in, in_c);
    if (s.n_img == 0 || !s.float_id)
    {
        STEREO_LOG(
            "FS_PATCH_REJECT images=%u float_id=%u",
            s.n_img,
            s.float_id);
        return false;
    }
    uint32_t n_patches = fs_count_patches(&s, in, in_c);
    /* Allocate new IDs above current bound */
    uint32_t nid           = in[3];
    uint32_t new_int_id    = s.int_id        ? s.int_id        : nid++;
    STEREO_LOG("FS_NID_ALLOC assigned=%u next=%u", new_int_id, nid);
    uint32_t new_v3f_id    = s.v3float_id    ? s.v3float_id    : nid++;
    STEREO_LOG("FS_NID_ALLOC assigned=%u next=%u", new_v3f_id, nid);
    uint32_t new_v3i_id    = s.v3int_id ? s.v3int_id : nid++;
    STEREO_LOG("FS_NID_ALLOC assigned=%u next=%u", new_v3i_id, nid);
    uint32_t new_v3u_id    = 0;
    if (s.uint_id)
        new_v3u_id = s.v3uint_id ? s.v3uint_id : nid++;
    STEREO_LOG("FS_NID_ALLOC assigned=%u next=%u", new_v3u_id, nid);
    uint32_t new_pin_id    = s.ptr_int_in_id ? s.ptr_int_in_id : nid++;
    STEREO_LOG("FS_NID_ALLOC assigned=%u next=%u", new_pin_id, nid);
    uint32_t new_vi_id     = s.vi_var_id     ? s.vi_var_id     : nid++;
    STEREO_LOG("FS_NID_ALLOC assigned=%u next=%u", new_vi_id, nid);
    uint32_t new_vi_type   = s.int_id ? s.int_id : new_int_id;
    bool     is_new_vi     = (s.vi_var_id == 0);
    bool     emit_vi_decorate  = is_new_vi;
    bool     emit_vi_variable  = is_new_vi;
    STEREO_LOG(
        "FS_SCAN_SUMMARY int=%u uint=%u v2i=%u v2u=%u v3i=%u v3u=%u",
        s.int_id,
        s.uint_id,
        s.v2int_id,
        s.v2uint_id,
        s.v3int_id,
        s.v3uint_id);
    for (uint32_t img = 0; img < s.n_img; ++img)
    {
        if (!s.images[img].patchable)
            continue;
        uint32_t replacement = 0;
        uint32_t replacement_sampled = 0;
        for (uint32_t prev = 0; prev < img; ++prev)
        {
            if (!s.images[prev].patchable)
                continue;
            if (s.images[prev].sampled_type != s.images[img].sampled_type)
                continue;
            if (s.images[prev].dim != s.images[img].dim ||
                s.images[prev].depth != s.images[img].depth ||
                s.images[prev].arrayed != s.images[img].arrayed ||
                s.images[prev].ms != s.images[img].ms ||
                s.images[prev].sampled != s.images[img].sampled ||
                s.images[prev].format != s.images[img].format)
                continue;
            if (!s.images[prev].replacement_type)
                continue;
            if (s.images[img].sampled != 2 &&
                !s.images[prev].replacement_sampled_type)
                continue;
            replacement = s.images[prev].replacement_type;
            replacement_sampled = s.images[prev].replacement_sampled_type;
            break;
        }
        if (replacement == 0)
        {
            replacement = nid++;
            bool sampled_type_reusable = s.images[img].sampled != 2 && s.images[img].sampled_type_id != 0;
            for (uint32_t other = 0; other < s.n_img; ++other)
            {
                if (other == img || s.images[other].sampled_type_id != s.images[img].sampled_type_id)
                    continue;
                if (!s.images[other].stereo)
                {
                    sampled_type_reusable = false;
                    break;
                }
                if (!s.images[other].patchable)
                    continue;
                if (s.images[other].dim != s.images[img].dim || s.images[other].depth != s.images[img].depth || s.images[other].arrayed != s.images[img].arrayed || s.images[other].ms != s.images[img].ms || s.images[other].sampled != s.images[img].sampled || s.images[other].format != s.images[img].format)
                {
                    sampled_type_reusable = false;
                    break;
                }
            }
            if (s.images[img].sampled == 2)
                replacement_sampled = 0;
            else if (sampled_type_reusable)
                replacement_sampled = s.images[img].sampled_type_id;
            else
                replacement_sampled = nid++;
            STEREO_LOG(
                "FS_REPLACEMENT_ALLOC "
                "idx=%u "
                "image=%u "
                "sampledType=%u "
                "replacement=%u "
                "replacementSampled=%u",
                img,
                s.images[img].id,
                s.images[img].sampled_type_id,
                replacement,
                replacement_sampled);
        }
        else
        {
            STEREO_LOG(
                "FS_REPLACEMENT_REUSE "
                "idx=%u "
                "image=%u "
                "sampledType=%u "
                "replacement=%u "
                "replacementSampled=%u",
                img,
                s.images[img].id,
                s.images[img].sampled_type_id,
                replacement,
                replacement_sampled);
        }
        s.images[img].replacement_type = replacement;
        s.images[img].replacement_sampled_type = replacement_sampled;
        STEREO_LOG(
            "FS_REPLACEMENT_ASSIGN "
            "idx=%u "
            "image=%u "
            "sampledType=%u "
            "owner=%u "
            "binding=%u "
            "replacement=%u "
            "replacementSampled=%u",
            img,
            s.images[img].id,
            s.images[img].sampled_type,
            s.images[img].owner_var,
            s.images[img].binding,
            s.images[img].replacement_type,
            s.images[img].replacement_sampled_type);
        STEREO_LOG(
            "FS_RESERVE_OWNER image=%u owner=%u binding=%u replacement=%u",
            s.images[img].id,
            s.images[img].owner_var,
            s.images[img].binding,
            s.images[img].replacement_type);
        STEREO_LOG(
            "FS_RESERVE_ARRAY_TYPE old=%u new=%u owner=%u binding=%u",
            s.images[img].id,
            s.images[img].replacement_type,
            s.images[img].owner_var,
            s.images[img].binding);
        STEREO_LOG(
            "IMAGE_RESERVED "
            "image=%u "
            "replacementImage=%u "
            "replacementSampled=%u "
            "replacementPointer=%u",
            s.images[img].id,
            s.images[img].replacement_type,
            s.images[img].replacement_sampled_type,
            s.images[img].replacement_pointer_type);
    }
    for (uint32_t img = 0; img < s.n_img; ++img)
    {
        if (!s.images[img].patchable)
            continue;
        uint32_t existing_pointer = 0;
        if (s.images[img].replacement_sampled_type != 0 && s.images[img].replacement_sampled_type == s.images[img].sampled_type_id)
        {
            for (size_t scan = 5; scan < in_c;)
            {
                uint32_t sw = in[scan] >> 16;
                uint32_t sop = in[scan] & 0xffffu;
                if (!sw || scan + sw > in_c)
                    break;
                if (sop == SpvOpTypePointer && sw >= 4 && in[scan + 2] == SpvStorageClassUniformConstant && in[scan + 3] == s.images[img].replacement_sampled_type)
                {
                    existing_pointer = in[scan + 1];
                    break;
                }
                scan += sw;
            }
        }
        s.images[img].replacement_pointer_type = existing_pointer ? existing_pointer : nid++;
    }
    for (uint32_t img = 0; img < s.n_img; ++img)
    {
        if (!s.images[img].patchable ||
            !s.images[img].stereo ||
            !s.images[img].runtime_array_type ||
            !s.images[img].descriptor_pointer_type ||
            !s.images[img].replacement_type)
            continue;
        for (uint32_t prev = 0; prev < img; ++prev)
        {
            if (s.images[prev].runtime_array_type == s.images[img].runtime_array_type &&
                s.images[prev].replacement_runtime_array_type)
            {
                s.images[img].replacement_runtime_array_type =
                s.images[prev].replacement_runtime_array_type;
                break;
            }
        }
        if (!s.images[img].replacement_runtime_array_type)
            s.images[img].replacement_runtime_array_type = nid++;
        for (uint32_t prev = 0; prev < img; ++prev)
        {
            if (s.images[prev].descriptor_pointer_type == s.images[img].descriptor_pointer_type &&
                s.images[prev].replacement_descriptor_pointer_type &&
                s.images[prev].replacement_runtime_array_type ==
                s.images[img].replacement_runtime_array_type)
            {
                s.images[img].replacement_descriptor_pointer_type =
                s.images[prev].replacement_descriptor_pointer_type;
                break;
            }
        }
        if (!s.images[img].replacement_descriptor_pointer_type)
            s.images[img].replacement_descriptor_pointer_type = nid++;
        STEREO_LOG(
            "FS_DESCRIPTOR_REPLACEMENT_ALLOC image=%u runtimeArray=%u replacementRuntimeArray=%u descriptorPointer=%u replacementDescriptorPointer=%u",
            s.images[img].id,
            s.images[img].runtime_array_type,
            s.images[img].replacement_runtime_array_type,
            s.images[img].descriptor_pointer_type,
            s.images[img].replacement_descriptor_pointer_type);
    }
    uint32_t samp_nid      = nid;
    uint32_t qsize_nid     = nid;
    /*
     * ImageSample/ImageFetch consume 5 ids.
     * ImageQuerySizeLod consumes only 4 ids,
     * but reserving 5 keeps accounting simple.
     */
    if (in_c > (UINT32_MAX-nid - n_patches * 10 - 32) / 8)
        return false;
    uint32_t new_bound     = nid + n_patches * 10 + 32 + (uint32_t)in_c * 8;
    STEREO_LOG(
        "FS_NID_INIT bound=%u nid=%u",
        new_bound,
        nid);
    SpvBuf ob;
    if (!sb_init(&ob, in_c + 60 + (size_t)n_patches * 28))
        return false;
    uint32_t id_bound = new_bound;
    bool *emitted_type = calloc(id_bound, sizeof(*emitted_type));
    if (!emitted_type)
    {
        free(emitted_type);
        sb_free(&ob);
        return false;
    }
    bool mv_added   = s.has_mv_cap;
    bool ext_done   = false;
    uint32_t spv_version = in[1];
    bool need_mv_ext =
        !s.has_mv_cap &&
        ((spv_version >> 16) == 1) &&
        (((spv_version >> 8) & 0xff) == 0);
    bool types_done = false;
    bool ep_done    = false;
    bool in_func    = false;
    /* Header */
    sb_push_n(&ob, in, 5);
    ob.w[3] = new_bound;
    for (size_t i = 5; i < in_c; ) {
        uint32_t op = in[i] & 0xffff; uint32_t wc = in[i] >> 16;
        if (!wc || i + wc > in_c)
        {
            free(emitted_type);
            sb_free(&ob);
            return false;
        }
        /* Emit MultiView capability immediately before the first non-capability. */
        if (!mv_added &&
            op != SpvOpCapability)
        {
            uint32_t mv[] =
            {
                op_(SpvOpCapability, 2),
                SpvCapabilityMultiView
            };
            sb_push_n(&ob, mv, 2);
            mv_added = true;
        }
        /* SPIR-V 1.0 requires SPV_KHR_multiview immediately after capabilities. */
        if (!ext_done &&
            need_mv_ext &&
            op != SpvOpCapability)
        {
            uint32_t e[] =
            {
                op_(SpvOpExtension, 6),
                0x5F565053, /* SPV_ */
                0x5F52484B, /* KHR_ */
                0x746C756D, /* mult */
                0x65697669, /* ivie */
                0x00000077  /* w */
            };
            sb_push_n(&ob, e, 6);
            ext_done = true;
        }
        /*
         * Inject BuiltIn ViewIndex at the beginning of the annotation section,
         * immediately before the first OpDecorate.
         */
        if (emit_vi_decorate &&
            op == SpvOpDecorate)
        {
            uint32_t d[] =
            {
                op_(SpvOpDecorate, 4),
                new_vi_id,
                SpvDecorationBuiltIn,
                SpvBuiltInViewIndex
            };
            sb_push_n(&ob, d, 4);
            uint32_t flat[] =
            {
                op_(SpvOpDecorate, 3),
                new_vi_id,
                SpvDecorationFlat
            };
            sb_push_n(&ob, flat, 3);
            /* only emit once */
            emit_vi_decorate = false;
        }
        if (op == SpvOpDecorate &&
            wc >= 4)
        {
            sb_push_n(&ob, &in[i], wc);
            i += wc;
            continue;
        }
        if ((op == SpvOpTypeImage && wc >= 9) ||
            (op == SpvOpTypePointer && wc >= 4))
        {
            bool definition_emitted = false;
            for (size_t scan = 5; scan < ob.n;)
            {
                uint32_t sw = ob.w[scan] >> 16;
                uint32_t sop = ob.w[scan] & 0xffffu;
                if (!sw || scan + sw > ob.n)
                    break;
                if (ob.w[scan + 1] == in[i + 1] &&
                    ((op == SpvOpTypeImage && sop == SpvOpTypeImage && sw >= 9) ||
                        (op == SpvOpTypePointer && sop == SpvOpTypePointer && sw >= 4)))
                {
                    definition_emitted = true;
                    break;
                }
                scan += sw;
            }
            if (definition_emitted)
            {
                i += wc;
                continue;
            }
        }
        if (op == SpvOpEntryPoint && !ep_done) {
            ep_done = true;
            if (new_vi_id != s.vi_var_id) {
                sb_push(&ob, ((wc+1)<<16)|SpvOpEntryPoint);
                sb_push_n(&ob, &in[i+1], wc-1);
                sb_push(&ob, new_vi_id);
            } else {
                sb_push_n(&ob, &in[i], wc);
                if (in[i + 1] < id_bound)
                {
                    emitted_type[in[i + 1]] = true;
                }
            }
            i += wc; continue;
        }
        if (op == SpvOpTypeFunction &&
            wc >= 3)
        {
            uint32_t function_type_id = in[i + 1];
            bool patched = false;
            uint32_t w[64];
            if (wc <= 64)
            {
                memcpy(w, &in[i], wc * sizeof(uint32_t));
                for (uint32_t fn = 0; fn < s.n_function; ++fn)
                {
                    if (s.functions[fn].type_id != function_type_id)
                        continue;
                    uint32_t first_param =
                    s.functions[fn].first_param;
                    for (uint32_t p = 0; p < s.n_param; ++p)
                    {
                        if (s.params[p].function_id !=
                            s.functions[fn].id)
                            continue;
                        if (p < first_param)
                            continue;
                        uint32_t function_param_index =
                        p - first_param;
                        uint32_t operand =
                        3 + function_param_index;
                        if (operand >= wc)
                            break;
                        uint32_t parameter_id =
                        s.params[p].id;
                        uint32_t replacement_pointer = 0;
                        for (uint32_t cidx = 0;
                            cidx < s.n_call;
                            ++cidx)
                        {
                            const FsCallInfo *call =
                            &s.calls[cidx];
                            if (call->parameter_id != parameter_id)
                                continue;
                            for (uint32_t img = 0;
                                img < s.n_img;
                                ++img)
                            {
                                const FsImageInfo *image =
                                &s.images[img];
                                if (image->owner_var !=
                                    call->argument_var)
                                    continue;
                                if (!image->stereo ||
                                    !image->replacement_pointer_type)
                                    continue;
                                replacement_pointer =
                                image->replacement_pointer_type;
                                break;
                            }
                            if (replacement_pointer)
                                break;
                        }
                        if (replacement_pointer &&
                            w[operand] != replacement_pointer)
                        {
                            STEREO_LOG(
                                "FS_FUNCTION_TYPE_REWRITE "
                                "function=%u "
                                "functionType=%u "
                                "param=%u "
                                "oldType=%u "
                                "newType=%u",
                                s.functions[fn].id,
                                function_type_id,
                                parameter_id,
                                w[operand],
                                replacement_pointer);
                            w[operand] =
                            replacement_pointer;
                            patched = true;
                        }
                    }
                }
                if (patched)
                {
                    sb_push_n(&ob, w, wc);
                    if (w[1] < id_bound)
                        emitted_type[w[1]] = true;
                    i += wc;
                    continue;
                }
            }
        }
        if (op == SpvOpTypeSampledImage &&
            wc >= 3)
        {
            uint32_t sampled_id = in[i + 1];
            uint32_t sampled_words[3] = {in[i], in[i + 1], in[i + 2]};
            for (uint32_t img = 0; img < s.n_img; ++img)
            {
                FsImageInfo *image = &s.images[img];
                if (!image->stereo ||
                    !image->replacement_type ||
                    image->sampled_type_id != sampled_id)
                    continue;
                uint32_t replacement_image = image->replacement_type;
                uint32_t existing_sampled_id = 0;
                bool replacement_sampled_exists = false;
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (!sw || scan + sw > in_c)
                        break;
                    if (scan != i && sop == SpvOpTypeSampledImage && sw >= 3 && in[scan + 2] == replacement_image)
                    {
                        existing_sampled_id = in[scan + 1];
                        replacement_sampled_exists = true;
                        break;
                    }
                    scan += sw;
                }
                if (!replacement_sampled_exists)
                {
                    for (size_t scan = 5; scan < ob.n;)
                    {
                        uint32_t sw = ob.w[scan] >> 16;
                        uint32_t sop = ob.w[scan] & 0xffffu;
                        if (!sw || scan + sw > ob.n)
                            break;
                        if (sop == SpvOpTypeSampledImage && sw >= 3 && ob.w[scan + 2] == replacement_image)
                        {
                            existing_sampled_id = ob.w[scan + 1];
                            replacement_sampled_exists = true;
                            break;
                        }
                        scan += sw;
                    }
                }
                bool compatible_image_type = false;
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (!sw || scan + sw > in_c)
                        break;
                    if (sop == SpvOpTypeImage && sw >= 9 && in[scan + 1] == in[i + 2])
                    {
                        compatible_image_type =
                        image->sampled != 2 &&
                        in[scan + 2] == image->sampled_type &&
                        in[scan + 3] == image->dim &&
                        in[scan + 6] == image->ms &&
                        in[scan + 7] == image->sampled &&
                        in[scan + 8] == image->format;
                        break;
                    }
                    scan += sw;
                }
                bool replacement_pointer_emitted = false;
                if (image->replacement_pointer_type < id_bound)
                    replacement_pointer_emitted = emitted_type[image->replacement_pointer_type];
                bool pointer_uses_sampled_type = false;
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (!sw || scan + sw > in_c)
                        break;
                    if (sop == SpvOpTypePointer && sw >= 4 &&
                        in[scan + 2] == SpvStorageClassUniformConstant &&
                        in[scan + 3] == sampled_id)
                    {
                        pointer_uses_sampled_type = true;
                        break;
                    }
                    scan += sw;
                }
                if (!replacement_sampled_exists && compatible_image_type &&
                    image->replacement_sampled_type == sampled_id &&
                    (replacement_pointer_emitted || pointer_uses_sampled_type))
                {
                    sampled_words[2] = replacement_image;
                    STEREO_LOG("FS_PATCH_SAMPLED_IMAGE sampled=%u oldImage=%u newImage=%u", sampled_id, in[i + 2], replacement_image);
                }
                else
                {
                    STEREO_LOG("FS_PATCH_SAMPLED_IMAGE_KEEP sampled=%u targetImage=%u existingSampled=%u compatible=%u pointerEmitted=%u replacementSampled=%u", sampled_id, replacement_image, existing_sampled_id, compatible_image_type, replacement_pointer_emitted, image->replacement_sampled_type);
                }
                break;
            }
            sb_push_n(&ob, sampled_words, 3);
            if (sampled_id < id_bound)
                emitted_type[sampled_id] = true;
            i += wc;
            continue;
        }
        if (op == SpvOpTypeRuntimeArray &&
            wc >= 3)
        {
            uint32_t runtime_array_id = in[i + 1];
            uint32_t element_type = in[i + 2];
            sb_push_n(&ob, &in[i], wc);
            if (runtime_array_id < id_bound)
                emitted_type[runtime_array_id] = true;
            for (uint32_t img = 0; img < s.n_img; ++img)
            {
                FsImageInfo *image = &s.images[img];
                if (!image->stereo ||
                    image->runtime_array_type != runtime_array_id ||
                    !image->replacement_runtime_array_type ||
                    !image->replacement_type ||
                    image->replacement_runtime_array_type >= id_bound ||
                    image->replacement_type >= id_bound ||
                    emitted_type[image->replacement_runtime_array_type])
                    continue;
                uint32_t replacement_element_type =
                    element_type == image->sampled_type_id &&
                    image->replacement_sampled_type ?
                    image->replacement_sampled_type :
                    image->replacement_type;
                uint32_t w[3] = {
                    (3u << 16) | SpvOpTypeRuntimeArray,
                    image->replacement_runtime_array_type,
                    replacement_element_type
                };
                sb_push_n(&ob, w, 3);
                emitted_type[image->replacement_runtime_array_type] = true;
                STEREO_LOG(
                    "FS_EMIT_REPLACEMENT_RUNTIME_ARRAY old=%u new=%u oldElement=%u newElement=%u",
                    runtime_array_id,
                    image->replacement_runtime_array_type,
                    element_type,
                    image->replacement_type);
            }
            i += wc;
            continue;
        }
        if (op == SpvOpTypePointer &&
            wc >= 4)
        {
            uint32_t pointer_id = in[i + 1];
            uint32_t storage = in[i + 2];
            uint32_t target_type = in[i + 3];
            bool pointer_already_emitted = false;
            for (size_t scan = 5; scan < ob.n;)
            {
                uint32_t sw = ob.w[scan] >> 16;
                uint32_t sop = ob.w[scan] & 0xffffu;
                if (!sw || scan + sw > ob.n)
                    break;
                if (sop == SpvOpTypePointer && sw >= 4 && ob.w[scan + 1] == pointer_id)
                {
                    pointer_already_emitted = true;
                    break;
                }
                scan += sw;
            }
            if (pointer_already_emitted)
            {
                i += wc;
                continue;
            }
            bool target_defined = target_type < id_bound && emitted_type[target_type];
            if (!target_defined)
            {
                for (size_t scan = 5; scan < ob.n;)
                {
                    uint32_t sw = ob.w[scan] >> 16;
                    uint32_t sop = ob.w[scan] & 0xffffu;
                    if (!sw || scan + sw > ob.n)
                        break;
                    if (sop == SpvOpTypeImage && sw >= 9 && ob.w[scan + 1] == target_type)
                    {
                        target_defined = true;
                        break;
                    }
                    scan += sw;
                }
            }
            if (!target_defined)
            {
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (!sw || scan + sw > in_c)
                        break;
                    if (sop == SpvOpTypeImage && sw >= 9 && in[scan + 1] == target_type)
                    {
                        bool target_is_stereo_replacement = false;
                        for (uint32_t img = 0; img < s.n_img; ++img)
                        {
                            if (s.images[img].stereo && s.images[img].replacement_type == target_type)
                            {
                                target_is_stereo_replacement = true;
                                break;
                            }
                        }
                        if (!target_is_stereo_replacement)
                        {
                            sb_push_n(&ob, &in[scan], sw);
                            if (target_type < id_bound)
                                emitted_type[target_type] = true;
                            target_defined = true;
                        }
                        break;
                    }
                    scan += sw;
                }
            }
            if (!target_defined)
            {
                STEREO_LOG("FS_POINTER_DEFER pointer=%u target=%u storage=%u", pointer_id, target_type, storage);
                i += wc;
                continue;
            }
            sb_push_n(&ob, &in[i], wc);
            if (pointer_id < id_bound)
                emitted_type[pointer_id] = true;
            for (uint32_t img = 0; img < s.n_img; ++img)
            {
                FsImageInfo *image = &s.images[img];
                if (!image->stereo ||
                    image->descriptor_pointer_type != pointer_id ||
                    !image->replacement_descriptor_pointer_type ||
                    !image->replacement_runtime_array_type ||
                    image->replacement_descriptor_pointer_type >= id_bound ||
                    image->replacement_runtime_array_type >= id_bound ||
                    emitted_type[image->replacement_descriptor_pointer_type] ||
                    !emitted_type[image->replacement_runtime_array_type])
                    continue;
                uint32_t w[4] = {
                    (4u << 16) | SpvOpTypePointer,
                    image->replacement_descriptor_pointer_type,
                    storage,
                    image->replacement_runtime_array_type
                };
                sb_push_n(&ob, w, 4);
                emitted_type[image->replacement_descriptor_pointer_type] = true;
                STEREO_LOG(
                    "FS_EMIT_REPLACEMENT_DESCRIPTOR_POINTER old=%u new=%u oldTarget=%u newTarget=%u",
                    pointer_id,
                    image->replacement_descriptor_pointer_type,
                    target_type,
                    image->replacement_runtime_array_type);
            }
            for (uint32_t img = 0; img < s.n_img; ++img)
            {
                FsImageInfo *image = &s.images[img];
                if (!image->stereo ||
                    !image->replacement_pointer_type)
                    continue;
                uint32_t replacement_target = 0;
                if (target_type == image->id &&
                    image->replacement_type)
                    replacement_target = image->replacement_type;
                else if (target_type == image->sampled_type_id &&
                    image->replacement_sampled_type)
                    replacement_target = image->replacement_sampled_type;
                if (!replacement_target || image->replacement_pointer_type >= id_bound ||
                    replacement_target >= id_bound)
                    continue;
                bool pointer_is_original = false;
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (!sw || scan + sw > in_c)
                        break;
                    if (sop == SpvOpTypePointer && sw >= 4 && in[scan + 1] == image->replacement_pointer_type)
                    {
                        pointer_is_original = true;
                        break;
                    }
                    scan += sw;
                }
                if (pointer_is_original || emitted_type[image->replacement_pointer_type])
                    continue;
                bool replacement_target_defined = false;
                for (size_t scan = 5; scan < ob.n;)
                {
                    uint32_t sw = ob.w[scan] >> 16;
                    uint32_t sop = ob.w[scan] & 0xffffu;
                    if (!sw || scan + sw > ob.n)
                        break;
                    if ((sop == SpvOpTypeImage && sw >= 9 && ob.w[scan + 1] == replacement_target) ||
                        (sop == SpvOpTypeSampledImage && sw >= 3 && ob.w[scan + 1] == replacement_target))
                    {
                        replacement_target_defined = true;
                        break;
                    }
                    scan += sw;
                }
                if (!replacement_target_defined)
                    continue;
                uint32_t w[4] = {(4u << 16) | SpvOpTypePointer, image->replacement_pointer_type, storage, replacement_target};
                STEREO_LOG(
                    "FS_EMIT_REPLACEMENT_POINTER "
                    "oldPointer=%u "
                    "newPointer=%u "
                    "storage=%u "
                    "oldTarget=%u "
                    "newTarget=%u "
                    "image=%u "
                    "binding=%u",
                    pointer_id,
                    image->replacement_pointer_type,
                    storage,
                    target_type,
                    replacement_target,
                    image->id,
                    image->binding);
                sb_push_n(&ob, w, 4);
                emitted_type[image->replacement_pointer_type] = true;
            }
            i += wc;
            continue;
        }
        if (op == SpvOpTypeImage && wc >= 9)
        {
            bool image_already_emitted = false;
            for (size_t scan = 5; scan < ob.n;)
            {
                uint32_t sw = ob.w[scan] >> 16;
                uint32_t sop = ob.w[scan] & 0xffffu;
                if (!sw || scan + sw > ob.n)
                    break;
                if (sop == SpvOpTypeImage && sw >= 9 && ob.w[scan + 1] == in[i + 1])
                {
                    image_already_emitted = true;
                    break;
                }
                scan += sw;
            }
            if (image_already_emitted)
            {
                i += wc;
                continue;
            }
        }
        /* Patch OpTypeImage: Dim=2D Arrayed=0 → Arrayed=1 (in-place word change) */
        if (op == SpvOpTypeImage &&
            wc >= 9 &&
            in[i + 3] == SpvDim2D &&
            in[i + 5] == 0)
        {
            STEREO_LOG(
                "FS_TYPEIMAGE_RAW "
                "id=%u "
                "sampledType=%u "
                "dim=%u "
                "depth=%u "
                "arrayed=%u "
                "ms=%u "
                "sampled=%u "
                "format=%u",
                in[i + 1],
                in[i + 2],
                in[i + 3],
                in[i + 4],
                in[i + 5],
                in[i + 6],
                in[i + 7],
                in[i + 8]);
            int img_idx = -1;
            for (uint32_t ii = 0; ii < s.n_img; ++ii)
            {
                STEREO_LOG(
                    "FS_IMAGE_ENTRY idx=%u id=%u owner=%u binding=%u stereo=%u sampledImage=%u",
                    ii,
                    s.images[ii].id,
                    s.images[ii].owner_var,
                    s.images[ii].binding,
                    s.images[ii].stereo,
                    s.images[ii].sampled_type_id);
                if (s.images[ii].id == in[i + 1])
                {
                    img_idx = (int)ii;
                    break;
                }
            }
            STEREO_LOG(
                "FS_IMAGE_MATCH_RESULT "
                "type=%u "
                "img_idx=%d "
                "n_img=%u",
                in[i + 1],
                img_idx,
                s.n_img);
            if (img_idx >= 0)
            {
                FsImageInfo *img = &s.images[img_idx];
                STEREO_LOG(
                    "FS_IMAGE_MATCH_BEGIN "
                    "idx=%d "
                    "image=%u "
                    "replacement=%u "
                    "owner=%u "
                    "binding=%u",
                    img_idx,
                    img->id,
                    img->replacement_type,
                    img->owner_var,
                    img->binding);
                uint32_t existing =
                    fs_find_matching_image_type(
                        in,
                        in_c,
                        img->sampled_type,
                        img->dim,
                        img->depth,
                        1,
                        img->ms,
                        img->sampled,
                        img->format);
                STEREO_LOG(
                    "FS_IMAGE_MATCH_RESULT "
                    "idx=%d "
                    "existing=%u",
                    img_idx,
                    existing);
                STEREO_LOG(
                    "FS_REUSE_IMAGE_CANDIDATE "
                    "image=%u "
                    "existing=%u "
                    "existingEmitted=%u",
                    img->id,
                    existing,
                    (existing < id_bound) ? emitted_type[existing] : 0);
                if (existing != 0 && existing < id_bound)
                {
                    bool existing_defined = false;
                    for (size_t scan = 5; scan < in_c;)
                    {
                        uint32_t sw = in[scan] >> 16;
                        uint32_t sop = in[scan] & 0xffffu;
                        if (sw == 0 || scan + sw > in_c)
                            break;
                        if (sop == SpvOpTypeImage && sw >= 9 && in[scan + 1] == existing && in[scan + 5] == 1 && in[scan + 2] == img->sampled_type && in[scan + 3] == img->dim && in[scan + 4] == img->depth && in[scan + 6] == img->ms && in[scan + 7] == img->sampled && in[scan + 8] == img->format)
                            existing_defined = true;
                        scan += sw;
                    }
                    if (existing == img->id)
                        existing_defined = false;
                    uint32_t existing_sampled = existing_defined ? fs_find_matching_sampled_image(in, in_c, existing) : 0;
                    bool sampled_defined = false;
                    for (size_t scan = 5; scan < in_c;)
                    {
                        uint32_t sw = in[scan] >> 16;
                        uint32_t sop = in[scan] & 0xffffu;
                        if (sw == 0 || scan + sw > in_c)
                            break;
                        if (sop == SpvOpTypeSampledImage && sw >= 3 && in[scan + 1] == existing_sampled && in[scan + 2] == existing)
                            sampled_defined = true;
                        scan += sw;
                    }
                    STEREO_LOG(
                        "FS_REUSE_IMAGE_TYPE "
                        "image=%u "
                        "existing=%u "
                        "existingSampled=%u "
                        "existingDefined=%u "
                        "sampledDefined=%u",
                        img->id,
                        existing,
                        existing_sampled,
                        existing_defined,
                        sampled_defined);
                    if (existing_defined && existing_sampled != 0 && sampled_defined)
                    {
                        uint32_t original_pointer_target = 0;
                        for (size_t scan = 5; scan < in_c;)
                        {
                            uint32_t sw = in[scan] >> 16;
                            uint32_t sop = in[scan] & 0xffffu;
                            if (sw == 0 || scan + sw > in_c)
                                break;
                            if (sop == SpvOpTypePointer && sw >= 4 && in[scan + 1] == img->pointer_type)
                            {
                                original_pointer_target = in[scan + 3];
                                break;
                            }
                            scan += sw;
                        }
                        uint32_t wanted_pointer_target = original_pointer_target == img->sampled_type_id ? existing_sampled : existing;
                        uint32_t existing_pointer = 0;
                        for (size_t scan = 5; scan < in_c;)
                        {
                            uint32_t sw = in[scan] >> 16;
                            uint32_t sop = in[scan] & 0xffffu;
                            if (sw == 0 || scan + sw > in_c)
                                break;
                            if (sop == SpvOpTypePointer && sw >= 4 && in[scan + 2] == SpvStorageClassUniformConstant && in[scan + 3] == wanted_pointer_target)
                            {
                                existing_pointer = in[scan + 1];
                                break;
                            }
                            scan += sw;
                        }
                        if (existing_pointer != 0 && existing_pointer < id_bound && wanted_pointer_target != 0)
                        {
                            img->replacement_type = existing;
                            img->replacement_sampled_type = existing_sampled;
                            img->replacement_pointer_type = existing_pointer;
                            for (uint32_t copy = 0; copy < s.n_img; ++copy)
                            {
                                if (s.images[copy].sampled_type_id != s.images[img_idx].sampled_type_id ||
                                    s.images[copy].sampled_type != s.images[img_idx].sampled_type ||
                                    s.images[copy].dim != s.images[img_idx].dim ||
                                    s.images[copy].depth != s.images[img_idx].depth ||
                                    s.images[copy].arrayed != s.images[img_idx].arrayed ||
                                    s.images[copy].ms != s.images[img_idx].ms ||
                                    s.images[copy].sampled != s.images[img_idx].sampled ||
                                    s.images[copy].format != s.images[img_idx].format)
                                    continue;
                                s.images[copy].replacement_type = existing;
                                s.images[copy].replacement_sampled_type = existing_sampled;
                                s.images[copy].replacement_pointer_type = existing_pointer;
                            }
                            STEREO_LOG(
                                "FS_REUSE_IMAGE_TYPE_FINAL "
                                "image=%u "
                                "replacement=%u "
                                "replacementSampled=%u "
                                "replacementPointer=%u",
                                img->id,
                                img->replacement_type,
                                img->replacement_sampled_type,
                                img->replacement_pointer_type);
                            sb_push_n(&ob, &in[i], wc);
                            if (in[i + 1] < id_bound)
                                emitted_type[in[i + 1]] = true;
                            i += wc;
                            continue;
                        }
                    }
                }
            }
            bool patch_this_type = false;
            int patch_img_idx = -1;
            for (uint32_t img = 0; img < s.n_img; ++img)
            {
                if (s.images[img].id != in[i + 1])
                    continue;
                STEREO_LOG(
                    "FS_IMAGE_TYPE_USER "
                    "type=%u "
                    "owner=%u "
                    "binding=%u "
                    "stereo=%u",
                    s.images[img].id,
                    s.images[img].owner_var,
                    s.images[img].binding,
                    s.images[img].stereo);
                if (s.images[img].stereo)
                {
                    STEREO_LOG(
                        "FS_PATCH_SELECT "
                        "idx=%u "
                        "image=%u "
                        "sampledType=%u "
                        "replacement=%u",
                        img,
                        s.images[img].id,
                        s.images[img].sampled_type,
                        s.images[img].replacement_type);
                    STEREO_LOG(
                        "FS_LOAD_WILL_REWRITE "
                        "image=%u "
                        "owner=%u "
                        "binding=%u "
                        "oldType=%u "
                        "newType=%u",
                        s.images[img].id,
                        s.images[img].owner_var,
                        s.images[img].binding,
                        s.images[img].pointer_type,
                        s.images[img].replacement_type);
                    patch_this_type = true;
                    patch_img_idx = (int)img;
                }
            }
            for (uint32_t img = 0; img < s.n_img; ++img)
            {
                if (s.images[img].stereo)
                {
                    STEREO_LOG(
                        "FS_RESERVED image=%u replacement=%u replacementSampled=%u",
                        s.images[img].id,
                        s.images[img].replacement_type,
                        s.images[img].replacement_sampled_type);
                }
            }
            if (!patch_this_type)
            {
                sb_push_n(&ob, &in[i], wc);
                if (in[i + 1] < id_bound)
                {
                    emitted_type[in[i + 1]] = true;
                }
                i += wc;
                continue;
            }
            /* Emit the original type unchanged. */
            sb_push_n(&ob, &in[i], wc);
            if (in[i + 1] < id_bound)
            {
                emitted_type[in[i + 1]] = true;
            }
            if (patch_img_idx < 0)
            {
                i += wc;
                continue;
            }
            uint32_t new_array_type = s.images[patch_img_idx].replacement_type;
            uint32_t duplicate_array_type = fs_find_matching_image_type(in, in_c, s.images[patch_img_idx].sampled_type, s.images[patch_img_idx].dim, s.images[patch_img_idx].depth, 1, s.images[patch_img_idx].ms, s.images[patch_img_idx].sampled, s.images[patch_img_idx].format);
            if (duplicate_array_type && duplicate_array_type != s.images[patch_img_idx].id)
            {
                if (new_array_type != duplicate_array_type)
                {
                STEREO_LOG("FS_SKIP_DUP_ARRAY_IMAGE original=%u replacement=%u existing=%u", s.images[patch_img_idx].id, new_array_type, duplicate_array_type);
                s.images[patch_img_idx].replacement_type = duplicate_array_type;
                for (uint32_t copy = 0; copy < s.n_img; ++copy)
                {
                    if (s.images[copy].sampled_type_id != s.images[patch_img_idx].sampled_type_id ||
                        s.images[copy].sampled_type != s.images[patch_img_idx].sampled_type ||
                        s.images[copy].dim != s.images[patch_img_idx].dim ||
                        s.images[copy].depth != s.images[patch_img_idx].depth ||
                        s.images[copy].arrayed != s.images[patch_img_idx].arrayed ||
                        s.images[copy].ms != s.images[patch_img_idx].ms ||
                        s.images[copy].sampled != s.images[patch_img_idx].sampled ||
                        s.images[copy].format != s.images[patch_img_idx].format)
                        continue;
                    s.images[copy].replacement_type = duplicate_array_type;
                }
                new_array_type = duplicate_array_type;
                }
                STEREO_LOG("FS_REUSE_ARRAY_TYPE original=%u existing=%u", s.images[patch_img_idx].id, new_array_type);
                i += wc;
                continue;
            }
            /* Emit the reserved cloned array type after its component type is defined. */
            bool replacement_image_emitted = false;
            for (size_t scan = 5; scan < ob.n;)
            {
                uint32_t sw = ob.w[scan] >> 16;
                uint32_t sop = ob.w[scan] & 0xffffu;
                if (!sw || scan + sw > ob.n)
                    break;
                if (sop == SpvOpTypeImage && sw >= 9 && ob.w[scan + 1] == new_array_type)
                {
                    replacement_image_emitted = true;
                    break;
                }
                scan += sw;
            }
            if (new_array_type == 0 || replacement_image_emitted)
            {
                i += wc;
                continue;
            }
            uint32_t new_sampled_type =
                s.images[patch_img_idx].replacement_sampled_type;
            STEREO_LOG(
                "FS_EMIT_ARRAY "
                "idx=%d "
                "image=%u "
                "replacement=%u "
                "replacementSampled=%u",
                patch_img_idx,
                s.images[patch_img_idx].id,
                new_array_type,
                new_sampled_type);
            STEREO_LOG(
                "IMAGE_EMIT "
                "oldImage=%u "
                "replacementImage=%u "
                "replacementSampled=%u "
                "replacementPointer=%u "
                "sampledType=%u",
                s.images[patch_img_idx].id,
                s.images[patch_img_idx].replacement_type,
                s.images[patch_img_idx].replacement_sampled_type,
                s.images[patch_img_idx].replacement_pointer_type,
                s.images[patch_img_idx].sampled_type);
            STEREO_LOG(
                "FS_EMIT_ARRAY_TYPE "
                "image=%u "
                "owner=%u "
                "binding=%u "
                "replacement=%u",
                s.images[patch_img_idx].id,
                s.images[patch_img_idx].owner_var,
                s.images[patch_img_idx].binding,
                new_array_type);
            uint32_t w[9];
            if (wc != 9)
            {
                sb_push_n(&ob, &in[i], wc);
                if (in[i + 1] < id_bound)
                    emitted_type[in[i + 1]] = true;
                i += wc;
                continue;
            }
            memcpy(w, &in[i], sizeof(w));
            w[1] = new_array_type;
            w[5] = 1;
            STEREO_LOG(
                "FS_TYPEIMAGE_PATCH "
                "sampledType=%u "
                "oldImageType=%u "
                "newImageType=%u",
                w[2],
                in[i + 1],
                new_array_type);
            STEREO_LOG(
                "FS_EMIT_ARRAY_IMAGE "
                "result=%u "
                "from=%u",
                w[1],
                in[i + 1]);
            STEREO_LOG(
                "FS_EMIT_ARRAY_WORDS "
                "%08x %08x %08x %08x %08x %08x %08x %08x %08x",
                w[0],
                w[1],
                w[2],
                w[3],
                w[4],
                w[5],
                w[6],
                w[7],
                w[8]);
            sb_push_n(&ob, w, wc);
            if (w[1] < id_bound)
            {
                emitted_type[w[1]] = true;
            }
            if (new_sampled_type != 0 &&
                s.images[patch_img_idx].sampled != 2 &&
                new_sampled_type < id_bound &&
                !emitted_type[new_sampled_type])
            {
                uint32_t existing_sampled =
                fs_find_matching_sampled_image(
                    in,
                    in_c,
                    new_array_type);
                bool sampled_is_original = false;
                for (size_t j = 5; j < in_c;)
                {
                    uint32_t wcj = in[j] >> 16;
                    uint32_t opj = in[j] & 0xffff;
                    if (!wcj || j + wcj > in_c)
                        break;
                    if (opj == SpvOpTypeSampledImage &&
                        wcj >= 3 &&
                        in[j + 1] == new_sampled_type)
                    {
                        sampled_is_original = true;
                        break;
                    }
                    j += wcj;
                }
                if (sampled_is_original)
                {
                    STEREO_LOG(
                        "FS_SKIP_ARRAY_SAMPLED_ORIGINAL "
                        "imageType=%u "
                        "sampledType=%u",
                        new_array_type,
                        new_sampled_type);
                }
                else if (existing_sampled == new_sampled_type)
                {
                    STEREO_LOG(
                        "FS_RESERVE_ARRAY_SAMPLED "
                        "imageType=%u "
                        "sampledType=%u",
                        new_array_type,
                        new_sampled_type);
                }
                else
                {
                    uint32_t sampled[] =
                    {
                        (3u << 16) | SpvOpTypeSampledImage,
                        new_sampled_type,
                        new_array_type
                    };
                    STEREO_LOG(
                        "FS_EMIT_ARRAY_SAMPLED "
                        "imageType=%u "
                        "sampledType=%u",
                        new_array_type,
                        new_sampled_type);
                    sb_push_n(&ob, sampled, 3);
                    emitted_type[new_sampled_type] = true;
                }
            }
            i += wc;
            continue;
        }
        if (op == SpvOpFunctionParameter &&
            wc >= 3)
        {
            uint32_t parameter_type = in[i + 1];
            uint32_t parameter_id = in[i + 2];
            uint32_t replacement_pointer = 0;
            uint32_t argument_var = 0;
            for (uint32_t p = 0; p < s.n_param; ++p)
            {
                if (s.params[p].id != parameter_id)
                    continue;
                for (uint32_t cidx = 0; cidx < s.n_call; ++cidx)
                {
                    const FsCallInfo *call = &s.calls[cidx];
                    if (call->parameter_id != parameter_id)
                        continue;
                    argument_var = call->argument_var;
                    for (uint32_t img = 0; img < s.n_img; ++img)
                    {
                        const FsImageInfo *image = &s.images[img];
                        if (image->owner_var != argument_var)
                            continue;
                        if (!image->stereo ||
                            !image->replacement_pointer_type ||
                            !image->replacement_sampled_type)
                            continue;
                        replacement_pointer =
                        image->replacement_pointer_type;
                        STEREO_LOG(
                            "FS_PARAM_REWRITE "
                            "param=%u "
                            "oldType=%u "
                            "newType=%u "
                            "argument=%u "
                            "owner=%u "
                            "binding=%u",
                            parameter_id,
                            parameter_type,
                            replacement_pointer,
                            argument_var,
                            image->owner_var,
                            image->binding);
                        break;
                    }
                    if (replacement_pointer)
                        break;
                }
                if (replacement_pointer)
                    break;
            }
            if (replacement_pointer)
            {
                uint32_t w[3];
                memcpy(w, &in[i], sizeof(w));
                w[1] = replacement_pointer;
                sb_push_n(&ob, w, wc);
                i += wc;
                continue;
            }
            STEREO_LOG(
                "FS_PARAM_EMIT_ORIGINAL "
                "param=%u "
                "type=%u",
                parameter_id,
                parameter_type);
            sb_push_n(&ob, &in[i], wc);
            i += wc;
            continue;
        }
        if (op == SpvOpVariable &&
            wc >= 4)
        {
            STEREO_LOG(
                "FS_VAR "
                "id=%u "
                "ptrType=%u "
                "storage=%u",
                in[i + 2],
                in[i + 1],
                in[i + 3]);
            bool patched = false;
            uint32_t variable_id = in[i + 2];
            uint32_t variable_pointer_type = in[i + 1];
            uint32_t variable_target_type = 0;
            if (in[i + 3] == SpvStorageClassUniformConstant)
            {
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (sw == 0 || scan + sw > in_c)
                        break;
                    if (sop == SpvOpTypePointer &&
                        sw >= 4 &&
                        in[scan + 1] == variable_pointer_type)
                    {
                        variable_target_type = in[scan + 3];
                        break;
                    }
                    scan += sw;
                }
                STEREO_LOG(
                    "FS_VAR_POINTER "
                    "var=%u "
                    "ptrType=%u "
                    "targetType=%u",
                    variable_id,
                    variable_pointer_type,
                    variable_target_type);
                uint32_t call_pointer_type = 0;
                uint32_t call_parameter_id = 0;
                uint32_t call_function_id = 0;
                uint32_t call_parameter_index = 0;
                for (uint32_t p = 0; p < s.n_param; ++p)
                {
                    for (uint32_t cidx = 0; cidx < s.n_call; ++cidx)
                    {
                        const FsCallInfo *call = &s.calls[cidx];
                        if (call->argument_var != variable_id ||
                            call->parameter_id != s.params[p].id)
                            continue;
                        call_parameter_id = s.params[p].id;
                        call_function_id = s.params[p].function_id;
                        call_parameter_index = s.params[p].index;
                        break;
                    }
                    if (call_parameter_id)
                        break;
                }
                if (call_parameter_id)
                {
                    uint32_t function_type_id = 0;
                    for (size_t scan = 5; scan < in_c;)
                    {
                        uint32_t sw = in[scan] >> 16;
                        uint32_t sop = in[scan] & 0xffffu;
                        if (sw == 0 || scan + sw > in_c)
                            break;
                        if (sop == SpvOpFunction &&
                            sw >= 5 &&
                            in[scan + 2] == call_function_id)
                        {
                            function_type_id = in[scan + 4];
                            break;
                        }
                        scan += sw;
                    }
                    if (function_type_id)
                    {
                        size_t scan = 5;
                        while (scan < ob.n)
                        {
                            uint32_t sw = ob.w[scan] >> 16;
                            uint32_t sop = ob.w[scan] & 0xffffu;
                            if (sw == 0 || scan + sw > ob.n)
                                break;
                            if (sop == SpvOpTypeFunction &&
                                sw >= 3 &&
                                ob.w[scan + 1] == function_type_id &&
                                call_parameter_index + 3 < sw)
                            {
                                call_pointer_type = ob.w[scan + 3 + call_parameter_index];
                                break;
                            }
                            scan += sw;
                        }
                    }
                }
                for (uint32_t img = 0; img < s.n_img; ++img)
                {
                    FsImageInfo *image = &s.images[img];
                    if (!image->stereo ||
                        !image->replacement_pointer_type)
                        continue;
                    bool owner_match = (image->owner_var == variable_id);
                    bool target_is_image = (variable_target_type == image->id);
                    bool target_is_sampled = (variable_target_type == image->sampled_type_id &&
                        image->replacement_sampled_type);
                    bool target_is_runtime_array =
                    (variable_target_type == image->runtime_array_type &&
                        image->replacement_runtime_array_type);
                    if (!owner_match)
                    {
                        STEREO_LOG(
                            "FS_VAR_OWNER_REJECT "
                            "var=%u "
                            "owner=%u "
                            "targetType=%u "
                            "image=%u "
                            "sampledType=%u "
                            "replacementSampled=%u",
                            variable_id,
                            image->owner_var,
                            variable_target_type,
                            image->id,
                            image->sampled_type_id,
                            image->replacement_sampled_type);
                        continue;
                    }
                    if (variable_target_type != 0 &&
                        !target_is_image &&
                        !target_is_sampled &&
                        !target_is_runtime_array)
                        continue;
                    uint32_t replacement_pointer =
                    target_is_runtime_array ?
                    image->replacement_descriptor_pointer_type :
                    image->replacement_pointer_type;
                    uint32_t replacement_target =
                    target_is_runtime_array ?
                    image->replacement_runtime_array_type :
                    (target_is_sampled ?
                        image->replacement_sampled_type :
                        image->replacement_type);
                    if (!replacement_pointer || !replacement_target)
                        continue;
                    if (!call_pointer_type &&
                        target_is_sampled &&
                        replacement_target == variable_target_type)
                    {
                        STEREO_LOG(
                            "FS_VAR_SAMPLED_UNCHANGED "
                            "var=%u "
                            "image=%u "
                            "pointer=%u "
                            "sampledType=%u",
                            variable_id,
                            image->id,
                            variable_pointer_type,
                            variable_target_type);
                        continue;
                    }
                    if (call_pointer_type)
                    {
                        uint32_t rewritten_parameter_type = 0;
                        for (size_t scan = 5; scan < ob.n;)
                        {
                            uint32_t sw = ob.w[scan] >> 16;
                            uint32_t sop = ob.w[scan] & 0xffffu;
                            if (sw == 0 || scan + sw > ob.n)
                                break;
                            if (sop == SpvOpTypeFunction &&
                                sw >= 3 &&
                                ob.w[scan + 2] == call_pointer_type)
                            {
                                rewritten_parameter_type = ob.w[scan + 3];
                                break;
                            }
                            scan += sw;
                        }
                        if (rewritten_parameter_type == 0)
                            rewritten_parameter_type = call_pointer_type;
                        if (rewritten_parameter_type >= id_bound)
                            continue;
                        uint32_t w[4];
                        memcpy(w, &in[i], sizeof(w));
                        w[1] = rewritten_parameter_type;
                        STEREO_LOG(
                            "FS_VAR_CALL_PATCH "
                            "var=%u "
                            "oldPtr=%u "
                            "newPtr=%u "
                            "parameter=%u "
                            "function=%u "
                            "index=%u",
                            variable_id,
                            in[i + 1],
                            w[1],
                            call_parameter_id,
                            call_function_id,
                            call_parameter_index);
                        sb_push_n(&ob, w, wc);
                        patched = true;
                        break;
                    }
                    STEREO_LOG(
                        "FS_VAR_IMAGE_MATCH "
                        "var=%u "
                        "image=%u "
                        "owner=%u "
                        "ownerMatch=%u "
                        "targetType=%u "
                        "replacementPtr=%u "
                        "replacementTarget=%u "
                        "sampledType=%u "
                        "replacementSampled=%u",
                        variable_id,
                        image->id,
                        image->owner_var,
                        owner_match,
                        variable_target_type,
                        image->replacement_pointer_type,
                        replacement_target,
                        image->sampled_type_id,
                        image->replacement_sampled_type);
                    if (replacement_pointer >= id_bound ||
                        replacement_target >= id_bound)
                    {
                        STEREO_LOG(
                            "FS_VAR_SKIP_UNDEFINED "
                            "var=%u "
                            "replacementPointer=%u "
                            "replacementTarget=%u "
                            "idBound=%u "
                            "set=%u "
                            "binding=%u",
                            variable_id,
                            image->replacement_pointer_type,
                            replacement_target,
                            id_bound,
                            image->set,
                            image->binding);
                        continue;
                    }
                    bool replacement_target_emitted = false;
                    for (size_t scan = 5; scan < ob.n;)
                    {
                        uint32_t sw = ob.w[scan] >> 16;
                        uint32_t sop = ob.w[scan] & 0xffffu;
                        if (!sw || scan + sw > ob.n)
                            break;
                        if (sop == SpvOpTypeImage && sw >= 9 && ob.w[scan + 1] == replacement_target)
                        {
                            replacement_target_emitted = true;
                            break;
                        }
                        scan += sw;
                    }
                    if (!replacement_target_emitted)
                    {
                        for (size_t scan = 5; scan < in_c;)
                        {
                            uint32_t sw = in[scan] >> 16;
                            uint32_t sop = in[scan] & 0xffffu;
                            if (!sw || scan + sw > in_c)
                                break;
                            if (sop == SpvOpTypeImage &&
                                sw >= 9 &&
                                in[scan + 1] == replacement_target)
                            {
                                sb_push_n(&ob, &in[scan], sw);
                                emitted_type[replacement_target] = true;
                                break;
                            }
                            scan += sw;
                        }
                    }
                    bool replacement_pointer_emitted = false;
                    for (size_t scan = 5; scan < ob.n;)
                    {
                        uint32_t sw = ob.w[scan] >> 16;
                        uint32_t sop = ob.w[scan] & 0xffffu;
                        if (!sw || scan + sw > ob.n)
                            break;
                        if (sop == SpvOpTypePointer && sw >= 4 && ob.w[scan + 1] == replacement_pointer)
                        {
                            replacement_pointer_emitted = true;
                            break;
                        }
                        scan += sw;
                    }
                    if (!replacement_pointer_emitted)
                    {
                        STEREO_LOG(
                            "FS_VAR_SKIP_POINTER_NOT_EMITTED "
                            "var=%u "
                            "replacementPointer=%u "
                            "replacementTarget=%u "
                            "set=%u "
                            "binding=%u",
                            variable_id,
                            replacement_pointer,
                            replacement_target,
                            image->set,
                            image->binding);
                        for (size_t scan = 5; scan < in_c;)
                        {
                            uint32_t sw = in[scan] >> 16;
                            uint32_t sop = in[scan] & 0xffffu;
                            if (!sw || scan + sw > in_c)
                                break;
                            if (sop == SpvOpTypePointer &&
                                sw >= 4 &&
                                in[scan + 1] == replacement_pointer &&
                                in[scan + 2] == in[i + 3] &&
                                in[scan + 3] == replacement_target)
                            {
                                sb_push_n(&ob, &in[scan], sw);
                                emitted_type[replacement_pointer] = true;
                                break;
                            }
                            scan += sw;
                        }
                        if (!emitted_type[replacement_pointer])
                        {
                            uint32_t pointer_words[4] = {
                                (4u << 16) | SpvOpTypePointer,
                                replacement_pointer,
                                in[i + 3],
                                replacement_target
                            };
                            sb_push_n(&ob, pointer_words, 4);
                            emitted_type[replacement_pointer] = true;
                            STEREO_LOG(
                                "FS_VAR_EMIT_POINTER "
                                "var=%u "
                                "pointer=%u "
                                "target=%u",
                                variable_id,
                                replacement_pointer,
                                replacement_target);
                        }
                    }
                    if (!emitted_type[replacement_pointer])
                        continue;
                    uint32_t w[4];
                    memcpy(w, &in[i], sizeof(w));
                    w[1] = replacement_pointer;
                    STEREO_LOG(
                        "FS_VAR_PATCH "
                        "var=%u "
                        "oldPtr=%u "
                        "newPtr=%u "
                        "sampledType=%u "
                        "set=%u "
                        "binding=%u",
                        variable_id,
                        in[i + 1],
                        w[1],
                        image->replacement_sampled_type,
                        image->set,
                        image->binding);
                    sb_push_n(&ob, w, wc);
                    patched = true;
                    break;
                }
            }
            if (!patched)
            {
                STEREO_LOG(
                    "FS_VAR_EMIT_ORIGINAL "
                    "var=%u "
                    "ptrType=%u "
                    "storage=%u",
                    variable_id,
                    variable_pointer_type,
                    in[i + 3]);
                sb_push_n(&ob, &in[i], wc);
            }
            i += wc;
            continue;
        }
        /* Inject new types + gl_ViewIndex variable before first OpFunction */
        if (op == SpvOpFunction && !types_done) {
            types_done = true;
            in_func    = true;
            /* BuiltIn decoration is emitted earlier in the annotation section. */
            if (!s.int_id) {
                uint32_t w[]={(4u<<16)|SpvOpTypeInt, new_int_id, 32, 1};
                sb_push_n(&ob,w,4); }
            if (!s.v3float_id) {
                uint32_t w[]={(4u<<16)|SpvOpTypeVector, new_v3f_id, s.float_id, 3};
                sb_push_n(&ob,w,4); }
            if (!s.v3int_id)
            {
                uint32_t w[]={(4u<<16)|SpvOpTypeVector, new_v3i_id, new_int_id, 3};
                sb_push_n(&ob,w,4);
            }
            bool v3u_type_defined = false;
            if (s.uint_id && new_v3u_id)
            {
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (!sw || scan + sw > in_c)
                        break;
                    if (sop == SpvOpTypeVector && sw >= 4 && in[scan + 1] == new_v3u_id && in[scan + 2] == s.uint_id && in[scan + 3] == 3)
                    {
                        v3u_type_defined = true;
                        break;
                    }
                    scan += sw;
                }
                if (!v3u_type_defined)
                {
                    uint32_t w[]={(4u<<16)|SpvOpTypeVector,new_v3u_id,s.uint_id,3};
                    sb_push_n(&ob,w,4);
                }
            }
            if (!s.ptr_int_in_id)
            {
                uint32_t w[]={(4u<<16)|32,new_pin_id,1,new_int_id};
                sb_push_n(&ob,w,4);
            }
            if (emit_vi_variable) {
                uint32_t w[]={(4u<<16)|SpvOpVariable, new_pin_id, new_vi_id, SpvStorageClassInput};
                sb_push_n(&ob,w,4); }
            sb_push_n(&ob, &in[i], wc);
            if (in[i + 1] < id_bound)
            {
                emitted_type[in[i + 1]] = true;
            }
            i += wc; continue;
        }
        if (op == SpvOpTypeArray &&
            wc >= 4)
        {
            int img = -1;
            for (uint32_t j = 0; j < s.n_img; ++j)
            {
                if (!s.images[j].stereo ||
                    !s.images[j].replacement_type ||
                    s.images[j].id != in[i + 2])
                    continue;
                img = (int)j;
                break;
            }
            if (img >= 0)
            {
                uint32_t w[4];
                memcpy(w, &in[i], sizeof(w));
                w[2] = s.images[img].replacement_type;
                sb_push_n(&ob, w, wc);
                if (w[1] < id_bound)
                    emitted_type[w[1]] = true;
                i += wc;
                continue;
            }
        }
        if (op == SpvOpVariable &&
            wc >= 4 &&
            in[i + 3] == SpvStorageClassUniformConstant)
        {
            uint32_t pointer_target = 0;
            for (size_t scan = 5; scan < in_c;)
            {
                uint32_t sw = in[scan] >> 16;
                uint32_t sop = in[scan] & 0xffffu;
                if (!sw || scan + sw > in_c)
                    break;
                if (sop == SpvOpTypePointer &&
                    sw >= 4 &&
                    in[scan + 1] == in[i + 1])
                {
                    pointer_target = in[scan + 3];
                    break;
                }
                scan += sw;
            }
            bool variable_rewritten = false;
            for (uint32_t j = 0; j < s.n_img; ++j)
            {
                FsImageInfo *image = &s.images[j];
                if (!image->stereo ||
                    image->owner_var != in[i + 2] ||
                    !image->replacement_pointer_type ||
                    !image->replacement_type ||
                    pointer_target != image->id)
                    continue;
                uint32_t *w = malloc(wc * sizeof(uint32_t));
                if (!w)
                    break;
                memcpy(w, &in[i], wc * sizeof(uint32_t));
                w[1] = image->replacement_pointer_type;
                sb_push_n(&ob, w, wc);
                free(w);
                variable_rewritten = true;
                break;
            }
            if (variable_rewritten)
            {
                i += wc;
                continue;
            }
        }
        if (op == SpvOpFunction) in_func = true;
        if (in_func &&
            (op == SpvOpAccessChain ||
                op == SpvOpInBoundsAccessChain ||
                op == SpvOpPtrAccessChain ||
                op == SpvOpInBoundsPtrAccessChain ||
                op == SpvOpCopyObject) &&
            wc >= 4)
        {
            uint32_t pointer_target = 0;
            for (size_t scan = 5; scan < in_c;)
            {
                uint32_t sw = in[scan] >> 16;
                uint32_t sop = in[scan] & 0xffffu;
                if (!sw || scan + sw > in_c)
                    break;
                if (sop == SpvOpTypePointer &&
                    sw >= 4 &&
                    in[scan + 1] == in[i + 1])
                {
                    pointer_target = in[scan + 3];
                    break;
                }
                scan += sw;
            }
            uint32_t replacement_pointer = 0;
            for (uint32_t j = 0; j < s.n_img; ++j)
            {
                FsImageInfo *image = &s.images[j];
                if (!image->stereo ||
                    !image->replacement_type ||
                    !image->replacement_pointer_type ||
                    (image->id != pointer_target &&
                        image->sampled_type_id != pointer_target))
                    continue;
                replacement_pointer = image->replacement_pointer_type;
                break;
            }
            bool copy_source_matches = op != SpvOpCopyObject || rt_spv_value_type(ob.w, ob.n, in[i + 3]) == replacement_pointer;
            if (replacement_pointer && in[i + 1] != replacement_pointer && copy_source_matches)
            {
                uint32_t replacement_target = 0;
                for (size_t scan = 5; scan < ob.n;)
                {
                    uint32_t sw = ob.w[scan] >> 16;
                    uint32_t sop = ob.w[scan] & 0xffffu;
                    if (!sw || scan + sw > ob.n)
                        break;
                    if (sop == SpvOpTypePointer && sw >= 4 && ob.w[scan + 1] == replacement_pointer)
                    {
                        replacement_target = ob.w[scan + 3];
                        break;
                    }
                    scan += sw;
                }
                if (replacement_target != 0)
                {
                uint32_t *w = malloc(wc * sizeof(uint32_t));
                if (!w)
                {
                    sb_push_n(&ob, &in[i], wc);
                    i += wc;
                    continue;
                }
                memcpy(w, &in[i], wc * sizeof(uint32_t));
                w[1] = replacement_pointer;
                sb_push_n(&ob, w, wc);
                free(w);
                i += wc;
                continue;
                }
            }
        }
        if (in_func &&
            op == SpvOpLoad &&
            wc >= 4)
        {
            uint32_t *w = malloc(wc * sizeof(uint32_t));
            if (!w)
            {
                sb_push_n(&ob, &in[i], wc);
                if (in[i + 1] < id_bound)
                    emitted_type[in[i + 1]] = true;
                i += wc;
                continue;
            }
            memcpy(w, &in[i], wc * sizeof(uint32_t));
            uint32_t pointer_id = in[i + 3];
            uint32_t pointer_owner = pointer_id;
            int pointer_load = fs_find_load(&s, pointer_id);
            if (pointer_load >= 0)
                pointer_owner = s.loads[pointer_load].owner_var;
            uint32_t pointer_type = 0;
            uint32_t pointer_target = 0;
            STEREO_LOG(
                "FS_LOAD_REWRITE_CHECK "
                "ptr=%u owner=%u",
                pointer_id,
                pointer_owner);
            STEREO_LOG(
                "FS_LOAD "
                "off=%zu "
                "result=%u "
                "type=%u "
                "ptr=%u",
                i,
                in[i + 2],
                in[i + 1],
                pointer_id);
            for (size_t scan = 5; scan < ob.n;)
            {
                uint32_t sw = ob.w[scan] >> 16;
                uint32_t sop = ob.w[scan] & 0xffffu;
                if (!sw || scan + sw > ob.n)
                    break;
                if ((sop == SpvOpVariable || sop == SpvOpFunctionParameter) && sw >= 3 && ob.w[scan + 2] == pointer_id)
                {
                    pointer_type = ob.w[scan + 1];
                    break;
                }
                if ((sop == SpvOpAccessChain ||
                    sop == SpvOpInBoundsAccessChain ||
                    sop == SpvOpPtrAccessChain ||
                    sop == SpvOpInBoundsPtrAccessChain) &&
                    sw >= 4 &&
                    ob.w[scan + 2] == pointer_id)
                {
                    pointer_type = ob.w[scan + 1];
                    break;
                }
                if (sop == SpvOpCopyObject && sw >= 4 && ob.w[scan + 2] == pointer_id)
                {
                    pointer_type = ob.w[scan + 1];
                    break;
                }
                scan += sw;
            }
            if (!pointer_type)
            {
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (!sw || scan + sw > in_c)
                        break;
                    if ((sop == SpvOpVariable ||
                    sop == SpvOpFunctionParameter ||
                    sop == SpvOpAccessChain ||
                    sop == SpvOpInBoundsAccessChain ||
                    sop == SpvOpPtrAccessChain ||
                    sop == SpvOpInBoundsPtrAccessChain ||
                    sop == SpvOpCopyObject) &&
                        sw >= (sop == SpvOpFunctionParameter ? 3u : 4u) &&
                        in[scan + 2] == pointer_id)
                    {
                        pointer_type = in[scan + 1];
                        break;
                    }
                    scan += sw;
                }
            }
            if (pointer_type)
            {
                for (size_t scan = 5; scan < ob.n;)
                {
                    uint32_t sw = ob.w[scan] >> 16;
                    uint32_t sop = ob.w[scan] & 0xffffu;
                    if (!sw || scan + sw > ob.n)
                        break;
                    if (sop == SpvOpTypePointer && sw >= 4 && ob.w[scan + 1] == pointer_type)
                    {
                        pointer_target = ob.w[scan + 3];
                        break;
                    }
                    scan += sw;
                }
                if (!pointer_target)
                {
                    for (size_t scan = 5; scan < in_c;)
                    {
                        uint32_t sw = in[scan] >> 16;
                        uint32_t sop = in[scan] & 0xffffu;
                        if (!sw || scan + sw > in_c)
                            break;
                        if (sop == SpvOpTypePointer && sw >= 4 && in[scan + 1] == pointer_type)
                        {
                            pointer_target = in[scan + 3];
                            break;
                        }
                        scan += sw;
                    }
                }
            }
            for (uint32_t j = 0; j < s.n_img; ++j)
            {
                FsImageInfo *image = &s.images[j];
                if (!image->stereo ||
                    image->owner_var != pointer_owner ||
                    !image->replacement_pointer_type)
                    continue;
                if (pointer_target == image->sampled_type_id &&
                    image->replacement_sampled_type)
                {
                    pointer_type = image->replacement_pointer_type;
                    pointer_target = image->replacement_sampled_type;
                    break;
                }
                if (pointer_target == image->id &&
                    image->replacement_type)
                {
                    pointer_type = image->replacement_pointer_type;
                    pointer_target = image->replacement_type;
                    break;
                }
            }
            STEREO_LOG(
                "FS_LOAD_POINTER_TYPE "
                "pointer=%u "
                "pointerType=%u "
                "pointerTarget=%u",
                pointer_id,
                pointer_type,
                pointer_target);
            bool load_rewritten = false;
            if (pointer_type && pointer_target)
            {
                w[1] = pointer_target;
                load_rewritten = true;
            }
            STEREO_LOG(
                "FS_LOAD_TARGET_CHECK "
                "pointer=%u "
                "pointerTarget=%u",
                pointer_id,
                pointer_target);
            if (!load_rewritten &&
                pointer_target != 0)
            {
                int img = -1;
                uint32_t replacement_load_type = 0;
                for (uint32_t j = 0; j < s.n_img; ++j)
                {
                    FsImageInfo *image = &s.images[j];
                    if (!image->stereo)
                        continue;
                    if (image->replacement_type &&
                        image->replacement_pointer_type &&
                        (image->replacement_type == pointer_target ||
                            image->id == pointer_target))
                    {
                        img = (int)j;
                        replacement_load_type = image->replacement_type;
                        break;
                    }
                    if (image->replacement_sampled_type &&
                        image->replacement_pointer_type &&
                        (image->replacement_sampled_type == pointer_target ||
                            image->sampled_type_id == pointer_target))
                    {
                        img = (int)j;
                        replacement_load_type = image->replacement_sampled_type;
                        break;
                    }
                }
                STEREO_LOG(
                    "FS_LOAD_IMAGE_MATCH "
                    "ptr=%u "
                    "pointerType=%u "
                    "pointerTarget=%u "
                    "img=%d "
                    "replacementLoadType=%u",
                    pointer_id,
                    pointer_type,
                    pointer_target,
                    img,
                    replacement_load_type);
                if (img >= 0 &&
                    replacement_load_type != 0 &&
                    w[1] != replacement_load_type)
                {
                    FsImageInfo *image = &s.images[img];
                        STEREO_LOG(
                            "FS_LOAD_PATCH "
                            "result=%u "
                            "oldType=%u "
                            "newType=%u "
                            "binding=%u",
                            w[2],
                            w[1],
                            replacement_load_type,
                            image->binding);
                        w[1] = replacement_load_type;
                        load_rewritten = true;
                }
            }
            if (pointer_type &&
                pointer_target &&
                w[1] != pointer_target)
            {
                bool pointer_decl_matches = false;
                for (size_t scan = 5; scan < ob.n;)
                {
                    uint32_t sw = ob.w[scan] >> 16;
                    uint32_t sop = ob.w[scan] & 0xffffu;
                    if (!sw || scan + sw > ob.n)
                        break;
                    if (sop == SpvOpTypePointer && sw >= 4 && ob.w[scan + 1] == pointer_type && ob.w[scan + 3] == pointer_target)
                    {
                        pointer_decl_matches = true;
                        break;
                    }
                    scan += sw;
                }
                if (pointer_decl_matches)
                {
                STEREO_LOG(
                    "FS_LOAD_POINTEE_FIX "
                    "result=%u "
                    "oldType=%u "
                    "newType=%u "
                    "ptr=%u",
                    w[2],
                    w[1],
                    pointer_target,
                    w[3]);
                w[1] = pointer_target;
                load_rewritten = true;
                }
            }
            STEREO_LOG(
                "FS_LOAD_FINAL "
                "result=%u "
                "resultType=%u "
                "ptr=%u "
                "pointerType=%u "
                "pointerTarget=%u "
                "rewritten=%u "
                "word0=%08x "
                "word1=%08x "
                "word2=%08x "
                "word3=%08x",
                w[2],
                w[1],
                w[3],
                pointer_type,
                pointer_target,
                load_rewritten,
                w[0],
                w[1],
                w[2],
                w[3]);
            STEREO_LOG(
                "FS_LOAD_TARGET_EMIT off=%zu "
                "result=%u "
                "resultType=%u "
                "ptr=%u "
                "expectedType=%u "
                "word1=%08x",
                i,
                w[2],
                w[1],
                w[3],
                pointer_target,
                w[1]);
            sb_push_n(&ob, w, wc);
            free(w);
            i += wc;
            continue;
        }
        if (in_func &&
            op == SpvOpImageTexelPointer &&
            wc >= 6)
        {
            uint32_t image_id = in[i + 3];
            uint32_t coord_id = in[i + 4];
            STEREO_LOG("TEXEL_PTR_ENTER off=%zu image=%u coord=%u vi=%u v3u=%u v3i=%u n_img=%u", i, image_id, coord_id, new_vi_id, new_v3u_id, new_v3i_id, s.n_img);
            int img_idx = -1;
            for (uint32_t j = 0; j < s.n_img; ++j)
            {
                STEREO_LOG("TEXEL_PTR_IMAGE idx=%u id=%u owner=%u stereo=%u replacement=%u", j, s.images[j].id, s.images[j].owner_var, s.images[j].stereo, s.images[j].replacement_type);
                FsImageInfo *image = &s.images[j];
                if (!image->stereo ||
                    !image->replacement_type ||
                    (image->owner_var != UINT32_MAX && image->owner_var != image_id && image->id != image_id))
                    continue;
                img_idx = (int)j;
                break;
            }
            if (img_idx >= 0 && new_vi_id && new_v3u_id && new_v3i_id)
            {
                STEREO_LOG("TEXEL_PTR_MATCH img=%u img_id=%u owner=%u idx=%d", image_id, s.images[img_idx].id, s.images[img_idx].owner_var, img_idx);
                uint32_t coord_type = 0;
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (!sw || scan + sw > in_c)
                    {
                        STEREO_LOG("TEXEL_PTR_SCAN_STOP off=%zu wc=%u in_c=%zu", scan, sw, in_c);
                        break;
                    }
                    if (sw >= 3 &&
                        in[scan + 2] == coord_id)
                    {
                        STEREO_LOG("TEXEL_PTR_COORD_DEF id=%u op=%u wc=%u type=%u", coord_id, sop, sw, in[scan + 1]);
                        if (sop == SpvOpCompositeConstruct ||
                            sop == SpvOpLoad ||
                            sop == SpvOpCopyObject ||
                            sop == SpvOpVectorShuffle ||
                            sop == SpvOpPhi ||
                            sop == SpvOpSelect ||
                            sop == SpvOpConstantComposite ||
                            sop == SpvOpSpecConstantComposite)
                        {
                            coord_type = in[scan + 1];
                            break;
                        }
                    }
                    scan += sw;
                }
                STEREO_LOG("TEXEL_PTR_COORD_RESULT coord=%u type=%u", coord_id, coord_type);
                uint32_t coord_component_type = 0;
                uint32_t coord_components = 0;
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (!sw || scan + sw > in_c)
                        break;
                    if (sop == SpvOpTypeVector &&
                        sw >= 4 &&
                        in[scan + 1] == coord_type)
                    {
                        coord_component_type = in[scan + 2];
                        coord_components = in[scan + 3];
                        break;
                    }
                    scan += sw;
                }
                bool coord_uint = coord_component_type != 0 &&
                coord_component_type == s.uint_id;
                bool coord_int = coord_component_type != 0 &&
                (coord_component_type == new_int_id ||
                    coord_component_type == s.int_id);
                uint32_t coord_v3_type = coord_uint ? new_v3u_id :
                coord_int ? new_v3i_id : 0;
                STEREO_LOG("TEXEL_PTR_CHECK img=%u coord=%u img_idx=%d coord_type=%u comp_type=%u comps=%u uint_id=%u int_id=%u new_int=%u v3u=%u v3i=%u v3type=%u vi=%u",
                    image_id, coord_id, img_idx, coord_type, coord_component_type, coord_components, s.uint_id, s.int_id, new_int_id, new_v3u_id, new_v3i_id, coord_v3_type, new_vi_id);
                if (coord_components == 2 && coord_v3_type)
                {
                    uint32_t view_id = samp_nid++;
                    uint32_t x_id = samp_nid++;
                    uint32_t y_id = samp_nid++;
                    uint32_t layer_id = view_id;
                    uint32_t new_coord_id = samp_nid++;
                    uint32_t load_view[] = {(4u << 16) | SpvOpLoad, new_int_id, view_id, new_vi_id};
                    sb_push_n(&ob, load_view, 4);
                    if (coord_uint)
                    {
                        layer_id = samp_nid++;
                        uint32_t convert_layer[] = {(4u << 16) | SpvOpBitcast, coord_component_type, layer_id, view_id};
                        sb_push_n(&ob, convert_layer, 4);
                    }
                    else if (coord_int)
                    {
                        layer_id = view_id;
                    }
                    uint32_t extract_x[] = {(5u << 16) | SpvOpCompositeExtract, coord_component_type, x_id, coord_id, 0};
                    uint32_t extract_y[] = {(5u << 16) | SpvOpCompositeExtract, coord_component_type, y_id, coord_id, 1};
                    sb_push_n(&ob, extract_x, 5);
                    sb_push_n(&ob, extract_y, 5);
                    uint32_t construct_coord[] = {(6u << 16) | SpvOpCompositeConstruct, coord_v3_type, new_coord_id, x_id, y_id, layer_id};
                    sb_push_n(&ob, construct_coord, 6);
                    uint32_t w[6];
                    memcpy(w, &in[i], sizeof(w));
                    w[4] = new_coord_id;
                    sb_push_n(&ob, w, wc);
                    i += wc;
                    continue;
                }
            }
        }
        if (op >= SpvOpImageSampleImplicitLod &&
            op <= SpvOpImageSampleProjDrefExplicitLod &&
            wc >= 5)
        {
            STEREO_LOG(
                "FS_SAMPLE_FOUND "
                "off=%zu "
                "opcode=%s "
                "result=%u "
                "sampledImage=%u "
                "coord=%u",
                i,
                spv_op_name(op),
                in[i + 2],
                in[i + 3],
                in[i + 4]);
        }
        if (in_func && op == SpvOpStore && wc >= 3)
        {
            uint32_t target = in[i+1];
            int vi = fs_var_index(&s, target);
            if (vi >= 0)
            {
                STEREO_LOG(
                    "FS_OUTPUT target=%u set=%u location=%u type=%u value=%u",
                    target,
                    s.vars[vi].set,
                    s.vars[vi].binding,
                    s.vars[vi].type,
                    in[i+2]);
            }
            else
            {
                STEREO_LOG(
                    "FS_OUTPUT_UNKNOWN target=%u value=%u",
                    target,
                    in[i+2]);
            }
        }
        /* Extend 2D sampling coordinate to 3D for patched loads */
        if (in_func && wc >= 5 &&
            (op == SpvOpImageSampleImplicitLod ||
             op == SpvOpImageSampleExplicitLod ||
             op == SpvOpImageSampleDrefImplicitLod ||
             op == SpvOpImageSampleDrefExplicitLod ||
             op == SpvOpImageSampleProjDrefImplicitLod ||
             op == SpvOpImageSampleProjDrefExplicitLod ||
             op == SpvOpImageGather ||
             op == SpvOpImageDrefGather))
        {
            STEREO_LOG(
                "FS extending sample/gather: op=%u sampledImage=%u coord=%u result=%u",
                op,
                in[i+3],
                in[i+4],
                in[i+2]);
            uint32_t coord_id = in[i+4];
            int coord_type = -1;
            for (uint32_t v = 0; v < s.n_var; ++v)
            {
                if (s.vars[v].id == coord_id)
                {
                    coord_type = s.vars[v].type;
                    break;
                }
            }
            STEREO_LOG(
                "FS_COORD "
                "coord=%u "
                "type=%d",
                coord_id,
                coord_type);
            uint32_t descriptor_var = 0;
            int load =
                fs_find_load(
                    &s,
                    in[i+3]);
            if (load < 0)
            {
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (sw == 0)
                        break;
                    if (sop == SpvOpLoad && sw >= 4 && in[scan + 2] == in[i + 3])
                    {
                        uint32_t ptr = in[scan + 3];
                        for (uint32_t vv = 0; vv < s.n_var; ++vv)
                        {
                            if (s.vars[vv].id != ptr)
                                continue;
                            if (s.vars[vv].storage != SpvStorageClassUniformConstant)
                                continue;
                            descriptor_var = s.vars[vv].id;
                            break;
                        }
                        STEREO_LOG(
                            "FS_SAMPLE_LOAD_FALLBACK "
                            "sampledImage=%u "
                            "ptr=%u "
                            "descriptor=%u "
                            "off=%zu",
                            in[i+3],
                            ptr,
                            descriptor_var,
                            scan);
                        break;
                    }
                    scan += sw;
                }
            }
            if (load >= 0)
            {
                descriptor_var =
                    s.loads[load].owner_var;
                int vi =
                    fs_var_index(
                        &s,
                        descriptor_var);
                STEREO_LOG(
                    "FS_SAMPLE_DESCRIPTOR image=%u descriptorVar=%u set=%u binding=%u",
                    in[i+3],
                    descriptor_var,
                    (vi >= 0) ? s.vars[vi].set : 0xffffffffu,
                    (vi >= 0) ? s.vars[vi].binding : 0xffffffffu);
                if (vi >= 0)
                {
                    STEREO_LOG(
                        "FS_DESCRIPTOR_TYPE "
                        "descriptor=%u "
                        "type=%u "
                        "storage=%u "
                        "set=%u "
                        "binding=%u",
                        descriptor_var,
                        s.vars[vi].type,
                        s.vars[vi].storage,
                        s.vars[vi].set,
                        s.vars[vi].binding);
                }
                STEREO_LOG(
                    "FS_SAMPLE_BINDING_DETAIL image=%u descriptor=%u binding=%u",
                    in[i+3],
                    descriptor_var,
                    (vi >= 0) ? s.vars[vi].binding : 0xffffffffu);
                STEREO_LOG(
                    "FS_SAMPLE_MATCH image=%u load=%d var=%u",
                    in[i+3],
                    load,
                    descriptor_var);
            }
            if (load < 0 && descriptor_var)
            {
                int vi = fs_var_index(&s, descriptor_var);
                STEREO_LOG(
                    "FS_SAMPLE_DESCRIPTOR_FALLBACK "
                    "image=%u "
                    "descriptor=%u "
                    "set=%u "
                    "binding=%u",
                    in[i+3],
                    descriptor_var,
                    (vi >= 0) ? s.vars[vi].set : 0xffffffffu,
                    (vi >= 0) ? s.vars[vi].binding : 0xffffffffu);
            }
            if (!descriptor_var)
            {
                uint32_t sampled_image_id = in[i+3];
                uint32_t image_id = 0;
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (sw == 0 || scan + sw > in_c)
                        break;
                    if (sop == SpvOpSampledImage &&
                        sw >= 5 &&
                        in[scan + 2] == sampled_image_id)
                    {
                        image_id = in[scan + 3];
                        STEREO_LOG(
                            "FS_SAMPLE_SAMPLEDIMAGE_CHAIN "
                            "sampledImage=%u "
                            "image=%u "
                            "off=%zu",
                            sampled_image_id,
                            image_id,
                            scan);
                        break;
                    }
                    scan += sw;
                }
                if (image_id)
                {
                    for (size_t scan = 5; scan < in_c;)
                    {
                        uint32_t sw = in[scan] >> 16;
                        uint32_t sop = in[scan] & 0xffffu;
                        if (sw == 0 || scan + sw > in_c)
                            break;
                        if (sop == SpvOpLoad &&
                            sw >= 4 &&
                            in[scan + 2] == image_id)
                        {
                            uint32_t ptr = in[scan + 3];
                            uint32_t descriptor_id = ptr;
                            for (size_t ps = 5; ps < in_c;)
                            {
                                uint32_t pw = in[ps] >> 16;
                                uint32_t pop = in[ps] & 0xffffu;
                                if (!pw || ps + pw > in_c)
                                    break;
                                if ((pop == SpvOpAccessChain ||
                                    pop == SpvOpInBoundsAccessChain ||
                                    pop == SpvOpPtrAccessChain) &&
                                    pw >= 4 &&
                                    in[ps + 2] == ptr)
                                {
                                    descriptor_id = in[ps + 3];
                                    break;
                                }
                                ps += pw;
                            }
                            for (uint32_t vv = 0; vv < s.n_var; ++vv)
                            {
                                if (s.vars[vv].id != descriptor_id)
                                    continue;
                                if (s.vars[vv].storage != SpvStorageClassUniformConstant)
                                    continue;
                                descriptor_var = descriptor_id;
                                STEREO_LOG(
                                    "FS_SAMPLE_SAMPLEDIMAGE_DESCRIPTOR "
                                    "sampledImage=%u "
                                    "image=%u "
                                    "ptr=%u "
                                    "descriptor=%u "
                                    "off=%zu",
                                    sampled_image_id,
                                    image_id,
                                    ptr,
                                    descriptor_var,
                                    scan);
                                break;
                            }
                            if (descriptor_var)
                                break;
                        }
                        scan += sw;
                    }
                }
            }
            if (!descriptor_var)
            {
                STEREO_LOG(
                    "FS_PATCH_REJECT_NO_DESCRIPTOR "
                    "sampledImage=%u "
                    "coord=%u",
                    in[i+3],
                    coord_id);
                sb_push_n(&ob, &in[i], wc);
                if (in[i + 1] < id_bound)
                {
                    emitted_type[in[i + 1]] = true;
                }
                i += wc;
                continue;
            }
            STEREO_LOG(
                "FS_SKIP_CANDIDATE "
                "sampledImage=%u "
                "descriptor=%u "
                "result=%u",
                in[i+3],
                descriptor_var,
                in[i+2]);
            int image_dim = -1;
            int image_idx = -1;
            uint32_t loaded_image_type = 0;
            for (size_t scan = 5; scan < in_c;)
            {
                uint32_t sw = in[scan] >> 16;
                uint32_t sop = in[scan] & 0xffffu;
                if (sw == 0 || scan + sw > in_c)
                    break;
                if (((sop == SpvOpLoad && sw >= 4) ||
                (sop == SpvOpSampledImage && sw >= 5)) &&
                    in[scan + 2] == in[i + 3])
                {
                    loaded_image_type = in[scan + 1];
                    break;
                }
                scan += sw;
            }
            uint32_t image_type_id = 0;
            for (size_t scan = 5; scan < in_c;)
            {
                uint32_t sw = in[scan] >> 16;
                uint32_t sop = in[scan] & 0xffffu;
                if (sw == 0 || scan + sw > in_c)
                    break;
                if (sop == SpvOpTypeSampledImage && sw >= 3 && in[scan + 1] == loaded_image_type)
                {
                    image_type_id = in[scan + 2];
                    break;
                }
                if (sop == SpvOpTypeImage && sw >= 9 && in[scan + 1] == loaded_image_type)
                {
                    image_type_id = loaded_image_type;
                    break;
                }
                scan += sw;
            }
            for (size_t scan = 5; scan < in_c;)
            {
                uint32_t sw = in[scan] >> 16;
                uint32_t sop = in[scan] & 0xffffu;
                if (sw == 0 || scan + sw > in_c)
                    break;
                if (sop == SpvOpTypeImage && sw >= 9 && in[scan + 1] == image_type_id)
                {
                    image_dim = (int)in[scan + 3];
                    break;
                }
                scan += sw;
            }
            for (uint32_t img = 0; img < s.n_img; ++img)
            {
                if (s.images[img].owner_var == descriptor_var ||
                    s.images[img].id == image_type_id ||
                    s.images[img].replacement_type == image_type_id)
                {
                    image_idx = (int)img;
                    break;
                }
            }
            int replacement_2d = 0;
            if (image_idx >= 0 &&
                s.images[image_idx].stereo &&
                s.images[image_idx].dim == SpvDim2D &&
                s.images[image_idx].replacement_type)
                replacement_2d = 1;
            if (!fs_should_patch_sample(&s, h, descriptor_var) && !replacement_2d)
            {
                STEREO_LOG(
                    "FS_PATCH_REJECT "
                    "sampledImage=%u "
                    "descriptorVar=%u "
                    "coord=%u",
                    in[i + 3],
                    descriptor_var,
                    in[i + 4]);
                sb_push_n(&ob, &in[i], wc);
                if (in[i + 1] < id_bound)
                {
                    emitted_type[in[i + 1]] = true;
                }
                i += wc;
                continue;
            }
            if (image_dim != SpvDim2D)
            {
                STEREO_LOG(
                    "FS_PATCH_REJECT_NON2D "
                    "sampledImage=%u "
                    "descriptor=%u "
                    "dim=%d "
                    "coord=%u "
                    "loadedType=%u",
                    in[i + 3],
                    descriptor_var,
                    image_dim,
                    coord_id,
                    loaded_image_type);
                sb_push_n(&ob, &in[i], wc);
                if (in[i + 1] < id_bound)
                {
                    emitted_type[in[i + 1]] = true;
                }
                i += wc;
                continue;
            }
            STEREO_LOG(
                "FS_PATCH_ENTER "
                "sampled=%u "
                "descriptor=%u",
                in[i + 3],
                descriptor_var);
            int vi = fs_var_index(&s, descriptor_var);
            STEREO_LOG(
                "FS_SAMPLE_PATCH_APPLY "
                "hash=%016llx "
                "image=%u "
                "descriptor=%u "
                "set=%u "
                "binding=%u",
                (unsigned long long)h,
                in[i+3],
                descriptor_var,
                (vi >= 0) ? s.vars[vi].set : 0xffffffffu,
                (vi >= 0) ? s.vars[vi].binding : 0xffffffffu);
            int sampled_type = -1;
            for (uint32_t v = 0; v < s.n_var; ++v)
            {
                if (s.vars[v].id == descriptor_var)
                {
                    sampled_type = s.vars[v].type;
                    break;
                }
            }
            STEREO_LOG(
                "FS_DESCRIPTOR_TYPES descriptor=%u sampledType=%d",
                descriptor_var,
                sampled_type);
            fs_dump_descriptor_chain(
                &s,
                in,
                in_c,
                descriptor_var);
            STEREO_LOG(
                "FS_DESCRIPTOR_CHAIN_DONE "
                "descriptor=%u "
                "sampledType=%d",
                descriptor_var,
                sampled_type);
            uint32_t id_lv  = samp_nid++;
            STEREO_LOG("FS_SAMPNID_ALLOC assigned=%u next=%u", id_lv, samp_nid);
            uint32_t id_cvt = samp_nid++;
            STEREO_LOG("FS_SAMPNID_ALLOC assigned=%u next=%u", id_cvt, samp_nid);
            uint32_t id_u   = samp_nid++;
            STEREO_LOG("FS_SAMPNID_ALLOC assigned=%u next=%u", id_u, samp_nid);
            uint32_t id_v   = samp_nid++;
            STEREO_LOG("FS_SAMPNID_ALLOC assigned=%u next=%u", id_v, samp_nid);
            uint32_t id_c3  = samp_nid++;
            STEREO_LOG("FS_SAMPNID_ALLOC assigned=%u next=%u", id_c3, samp_nid);
            bool projected_dref =
            (op == SpvOpImageSampleProjDrefImplicitLod ||
                op == SpvOpImageSampleProjDrefExplicitLod);
            uint32_t id_q = projected_dref ? samp_nid++ : 0;
            uint32_t id_u_proj = projected_dref ? samp_nid++ : 0;
            uint32_t id_v_proj = projected_dref ? samp_nid++ : 0;
            uint32_t id_dref_proj = projected_dref ? samp_nid++ : 0;
            /* OpLoad %int %vi → id_lv */
            { uint32_t w[]={(4u<<16)|SpvOpLoad, new_int_id, id_lv, new_vi_id};
              sb_push_n(&ob,w,4); }
            /* OpConvertSToF %float id_lv → id_cvt */
            { uint32_t w[]={(4u<<16)|SpvOpConvertSToF, s.float_id, id_cvt, id_lv};
              sb_push_n(&ob,w,4); }
            /* OpCompositeExtract %float coord 0 → id_u */
            { uint32_t w[]={(5u<<16)|SpvOpCompositeExtract, s.float_id, id_u, coord_id, 0};
              sb_push_n(&ob,w,5); }
            /* OpCompositeExtract %float coord 1 → id_v */
            { uint32_t w[]={(5u<<16)|SpvOpCompositeExtract, s.float_id, id_v, coord_id, 1};
              sb_push_n(&ob,w,5); }
            uint32_t coord_x = id_u;
            uint32_t coord_y = id_v;
            if (projected_dref)
            {
                { uint32_t w[]={(5u<<16)|SpvOpCompositeExtract, s.float_id, id_q, coord_id, 2};
                sb_push_n(&ob,w,5); }
                { uint32_t w[]={(5u<<16)|SpvOpFDiv, s.float_id, id_u_proj, id_u, id_q};
                sb_push_n(&ob,w,5); }
                { uint32_t w[]={(5u<<16)|SpvOpFDiv, s.float_id, id_v_proj, id_v, id_q};
                sb_push_n(&ob,w,5); }
                { uint32_t w[]={(5u<<16)|SpvOpFDiv, s.float_id, id_dref_proj, in[i+5], id_q};
                sb_push_n(&ob,w,5); }
                coord_x = id_u_proj;
                coord_y = id_v_proj;
            }
            /* OpCompositeConstruct %v3float coord_x coord_y id_cvt → id_c3 */
            { uint32_t w[]={(6u<<16)|SpvOpCompositeConstruct, new_v3f_id, id_c3, coord_x, coord_y, id_cvt};
              sb_push_n(&ob,w,6); }
            /* Emit modified sample instruction: word[4] = new coord */
            STEREO_LOG(
                "FS_SAMPLE_REWRITE "
                "result=%u "
                "sampledImage=%u "
                "descriptor=%u "
                "coord2d=%u "
                "coord3d=%u "
                "opcode=%s",
                in[i + 2],
                in[i + 3],
                descriptor_var,
                coord_id,
                id_c3,
                spv_op_name(op));
            STEREO_LOG(
                "FS_SAMPLE_REWRITE_DONE "
                "off=%zu "
                "opcode=%s "
                "result=%u "
                "sampledImage=%u "
                "coord=%u",
                i,
                spv_op_name(op),
                in[i + 2],
                in[i + 3],
                in[i + 4]);
            STEREO_LOG(
                "FS_COORD_PATCH "
                "off=%zu "
                "oldCoord=%u "
                "newCoord=%u",
                i,
                in[i + 4],
                id_c3);
            STEREO_LOG(
                "FS_EMIT_SAMPLE "
                "opcode=%s "
                "sampledImage=%u "
                "coordOld=%u "
                "coordNew=%u",
                spv_op_name(op),
                in[i + 3],
                in[i + 4],
                id_c3);
            uint32_t rewritten_opcode = op;
            if (op == SpvOpImageSampleProjDrefImplicitLod)
                rewritten_opcode = SpvOpImageSampleDrefImplicitLod;
            else if (op == SpvOpImageSampleProjDrefExplicitLod)
                rewritten_opcode = SpvOpImageSampleDrefExplicitLod;
            sb_push(&ob, (in[i] & 0xffff0000u) | rewritten_opcode); /* opcode */
            sb_push(&ob, in[i+1]);        /* result type */
            sb_push(&ob, in[i+2]);        /* result id */
            sb_push(&ob, in[i+3]);        /* sampled image (unchanged) */
            sb_push(&ob, id_c3);          /* new 3D coordinate */
            if (projected_dref)
            {
                STEREO_LOG(
                    "FS_PROJECTED_DREF_REWRITE "
                    "hash=%016llx source=%u target=%u sampledImage=%u "
                    "coord=%u q=%u dref=%u newDref=%u layer=%u",
                    (unsigned long long)h,
                    op,
                    rewritten_opcode,
                    in[i+3],
                    coord_id,
                    id_q,
                    in[i+5],
                    id_dref_proj,
                    id_cvt);
                sb_push(&ob, id_dref_proj);
                if (wc > 6) sb_push_n(&ob, &in[i+6], wc-6);
            }
            else
            {
            if (wc > 5) sb_push_n(&ob, &in[i+5], wc-5); /* image operands */
            }
            size_t out = ob.n - wc;
            STEREO_LOG(
                "FS_EMIT_SAMPLE_IDS "
                "sampledImage=%u "
                "coord=%u",
                ob.w[out + 3],
                ob.w[out + 4]);
            STEREO_LOG(
                "FS_EMIT_WORDS %08x %08x %08x %08x %08x",
                ob.w[out + 0],
                ob.w[out + 1],
                ob.w[out + 2],
                ob.w[out + 3],
                ob.w[out + 4]);
            STEREO_LOG(
                "FS_SAMPLE_WRITTEN "
                "opcode=%s "
                "sampled=%u "
                "coord=%u "
                "wc=%u",
                spv_op_name(op),
                in[i + 3],
                id_c3,
                wc);
            i += wc; continue;
        }
        if (in_func &&
            op == SpvOpImage &&
            wc >= 4)
        {
            if ((in[i + 2] == 170 && in[i + 3] == 169) ||
                (in[i + 2] == 38 && in[i + 3] == 37))
            {
                STEREO_LOG(
                    "FS_TARGET_IMAGE "
                    "result=%u "
                    "resultType=%u "
                    "sampledImage=%u",
                    in[i + 2],
                    in[i + 1],
                    in[i + 3]);
            }
            STEREO_LOG(
                "FS_PATCH_IMAGE_VISIT result=%u resultType=%u sampledImage=%u",
                in[i + 2],
                in[i + 1],
                in[i + 3]);
            if (wc != 4)
            {
                sb_push_n(&ob, &in[i], wc);
                if (in[i + 1] < id_bound)
                    emitted_type[in[i + 1]] = true;
                i += wc;
                continue;
            }
            uint32_t w[4];
            memcpy(w, &in[i], sizeof(w));
            uint32_t sampled_type = 0;
            uint32_t sampled_image_type = 0;
            for (size_t scan = 5; scan < ob.n;)
            {
                uint32_t sw = ob.w[scan] >> 16;
                uint32_t sop = ob.w[scan] & 0xffffu;
                if (sw == 0 || scan + sw > ob.n)
                    break;
                if (sop == SpvOpLoad && sw >= 4 && ob.w[scan + 2] == in[i + 3])
                {
                    sampled_type = ob.w[scan + 1];
                    break;
                }
                scan += sw;
            }
            if (sampled_type)
            {
                for (size_t scan = 5; scan < ob.n;)
                {
                    uint32_t sw = ob.w[scan] >> 16;
                    uint32_t sop = ob.w[scan] & 0xffffu;
                    if (sw == 0 || scan + sw > ob.n)
                        break;
                    if (sop == SpvOpTypeSampledImage && sw >= 3 &&
                        ob.w[scan + 1] == sampled_type)
                    {
                        sampled_image_type = ob.w[scan + 2];
                        break;
                    }
                    scan += sw;
                }
                if (sampled_image_type)
                {
                    w[1] = sampled_image_type;
                    STEREO_LOG(
                        "FS_OPIMAGE_USE_SAMPLED_TYPE "
                        "result=%u "
                        "sampledImage=%u "
                        "sampledType=%u "
                        "imageType=%u",
                        w[2],
                        in[i + 3],
                        sampled_type,
                        sampled_image_type);
                    sb_push_n(&ob, w, wc);
                    if (w[1] < id_bound)
                        emitted_type[w[1]] = true;
                    i += wc;
                    continue;
                }
            }
            STEREO_LOG(
                "FS_OPIMAGE_SAMPLED_TYPE "
                "sampledImage=%u "
                "sampledType=%u "
                "imageType=%u",
                in[i + 3],
                sampled_type,
                sampled_image_type);
            if (sampled_image_type)
            {
                for (uint32_t img = 0; img < s.n_img; ++img)
                {
                    if (!s.images[img].replacement_type)
                        continue;
                    if (s.images[img].id != sampled_image_type &&
                        s.images[img].replacement_type != sampled_image_type)
                        continue;
                    if (s.images[img].replacement_type >= id_bound ||
                        !emitted_type[s.images[img].replacement_type])
                    {
                        STEREO_LOG(
                            "FS_OPIMAGE_TYPE_SKIP_UNEMITTED "
                            "result=%u "
                            "oldType=%u "
                            "replacementType=%u "
                            "sampledImage=%u "
                            "image=%u "
                            "emitted=%u",
                            w[2],
                            w[1],
                            s.images[img].replacement_type,
                            in[i + 3],
                            s.images[img].id,
                            s.images[img].replacement_type < id_bound ?
                            emitted_type[s.images[img].replacement_type] : 0);
                        continue;
                    }
                    STEREO_LOG(
                        "FS_OPIMAGE_TYPE_REWRITE "
                        "result=%u "
                        "oldType=%u "
                        "newType=%u "
                        "sampledImage=%u "
                        "image=%u",
                        w[2],
                        w[1],
                        s.images[img].replacement_type,
                        in[i + 3],
                        s.images[img].id);
                    w[1] = s.images[img].replacement_type;
                    break;
                }
            }
            int load = fs_find_load(&s, in[i + 3]);
            STEREO_LOG(
                "FS_PATCH_IMAGE_LOADINDEX sampledImage=%u load=%d",
                in[i + 3],
                load);
            if (load < 0)
            {
                for (uint32_t ii = 0; ii < s.n_load; ++ii)
                {
                    STEREO_LOG(
                        "FS_LOAD_ENTRY "
                        "idx=%u "
                        "id=%u "
                        "owner=%u "
                        "source=%u",
                        ii,
                        s.loads[ii].id,
                        s.loads[ii].owner_var,
                        s.loads[ii].source_id);
                }
            }
            STEREO_LOG(
                "FS_PATCH_IMAGE load=%d sampledImage=%u",
                load,
                in[i + 3]);
            if (load >= 0)
            {
                STEREO_LOG(
                    "FS_PATCH_IMAGE_LOAD "
                    "sampledImage=%u "
                    "owner=%u "
                    "binding=%u",
                    in[i + 3],
                    s.loads[load].owner_var,
                    s.loads[load].binding);
                uint32_t owner = s.loads[load].owner_var;
                STEREO_LOG(
                    "FS_PATCH_OWNER sampledImage=%u owner=%u",
                    in[i + 3],
                    owner);
                for (uint32_t img = 0; img < s.n_img; ++img)
                {
                    if (s.images[img].owner_var != owner)
                        continue;
                    if (!s.images[img].stereo)
                        continue;
                    if (s.images[img].dim != SpvDim2D)
                        continue;
                    STEREO_LOG(
                        "FS_PATCH_OWNER_IMAGE "
                        "idx=%u "
                        "image=%u "
                        "owner=%u "
                        "sampledType=%u "
                        "replacement=%u",
                        img,
                        s.images[img].id,
                        owner,
                        s.images[img].sampled_type_id,
                        s.images[img].replacement_type);
                    if (s.images[img].replacement_type &&
                        s.images[img].replacement_type < id_bound &&
                        emitted_type[s.images[img].replacement_type])
                    {
                        w[1] = s.images[img].replacement_type;
                        STEREO_LOG(
                            "FS_PATCH_IMAGE_OWNER_REWRITE "
                            "result=%u "
                            "oldType=%u "
                            "newType=%u "
                            "owner=%u",
                            w[2],
                            in[i + 1],
                            w[1],
                            owner);
                        break;
                    }
                }
                for (uint32_t img = 0; img < s.n_img; ++img)
                {
                    if (s.images[img].owner_var != owner)
                        continue;
                    if (!s.images[img].stereo)
                        continue;
                    if (s.images[img].dim != SpvDim2D)
                        continue;
                    STEREO_LOG(
                        "FS_SAMPLE_IMAGE_DIM "
                        "idx=%u "
                        "image=%u "
                        "dim=%u "
                        "stereo=%u "
                        "sampledType=%u "
                        "owner=%u "
                        "binding=%u",
                        img,
                        s.images[img].id,
                        s.images[img].dim,
                        s.images[img].stereo,
                        s.images[img].sampled_type_id,
                        s.images[img].owner_var,
                        s.images[img].binding);
                    STEREO_LOG(
                        "FS_PATCH_OWNER_MATCH idx=%u",
                        img);
                    STEREO_LOG(
                        "FS_PATCH_TYPES "
                        "idx=%u "
                        "sampledType=%u "
                        "replacementSampled=%u "
                        "replacementImage=%u",
                        img,
                        s.images[img].sampled_type_id,
                        s.images[img].replacement_sampled_type,
                        s.images[img].replacement_type);
                    if (!s.images[img].replacement_type)
                        continue;
                    if (s.images[img].replacement_type >= id_bound ||
                        !emitted_type[s.images[img].replacement_type])
                    {
                        STEREO_LOG(
                            "FS_PATCH_IMAGE_REWRITE_SKIP_UNEMITTED "
                            "result=%u "
                            "oldType=%u "
                            "replacementType=%u "
                            "image=%u "
                            "emitted=%u",
                            w[2],
                            w[1],
                            s.images[img].replacement_type,
                            s.images[img].id,
                            s.images[img].replacement_type < id_bound ?
                            emitted_type[s.images[img].replacement_type] : 0);
                        continue;
                    }
                    STEREO_LOG(
                        "FS_PATCH_IMAGE_REWRITE result=%u oldType=%u newType=%u",
                        w[2],
                        w[1],
                        s.images[img].replacement_type);
                    w[1] = s.images[img].replacement_type;
                    break;
                }
                if (w[1] == in[i + 1])
                {
                    int source_var = fs_var_index(&s, s.loads[load].source_id);
                    int loaded_type = (source_var >= 0) ? s.vars[source_var].type : -1;
                    STEREO_LOG(
                        "FS_PATCH_TYPE_FALLBACK "
                        "sampledImage=%u "
                        "source=%u "
                        "loadedType=%d",
                        in[i + 3],
                        s.loads[load].source_id,
                        loaded_type);
                    if (loaded_type >= 0)
                    {
                        for (uint32_t img = 0; img < s.n_img; ++img)
                        {
                            if (s.images[img].dim != SpvDim2D)
                                continue;
                            if (s.images[img].sampled_type_id != (uint32_t)loaded_type)
                                continue;
                            if (!s.images[img].replacement_type ||
                                s.images[img].replacement_type >= id_bound ||
                                !emitted_type[s.images[img].replacement_type])
                                continue;
                            STEREO_LOG(
                                "FS_PATCH_TYPE_MATCH "
                                "sampledImage=%u "
                                "sampledType=%d "
                                "imageType=%u "
                                "replacement=%u",
                                in[i + 3],
                                loaded_type,
                                s.images[img].id,
                                s.images[img].replacement_type);
                            w[1] = s.images[img].replacement_type;
                            break;
                        }
                    }
                }
            }
            if (w[1] == in[i + 1])
            {
                uint32_t sampled_type = 0;
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (sw == 0)
                        break;
                    if (sop == SpvOpLoad && sw >= 4 && in[scan + 2] == in[i + 3])
                    {
                        sampled_type = in[scan + 1];
                        STEREO_LOG(
                            "FS_PATCH_IMAGE_LOADTYPE "
                            "sampledImage=%u "
                            "sampledType=%u "
                            "loadOff=%zu",
                            in[i + 3],
                            sampled_type,
                            scan);
                        break;
                    }
                    scan += sw;
                }
                if (sampled_type)
                {
                    for (uint32_t img = 0; img < s.n_img; ++img)
                    {
                        if (s.images[img].dim != SpvDim2D)
                            continue;
                        if (s.images[img].sampled_type_id != sampled_type)
                            continue;
                        if (!s.images[img].replacement_type ||
                            s.images[img].replacement_type >= id_bound ||
                            !emitted_type[s.images[img].replacement_type])
                            continue;
                        STEREO_LOG(
                            "FS_PATCH_IMAGE_TYPE_MATCH "
                            "sampledImage=%u "
                            "sampledType=%u "
                            "imageType=%u "
                            "replacement=%u",
                            in[i + 3],
                            sampled_type,
                            s.images[img].id,
                            s.images[img].replacement_type);
                        w[1] = s.images[img].replacement_type;
                        break;
                    }
                }
            }
            if (w[1] < id_bound && w[1] != in[i + 1] && !emitted_type[w[1]])
            {
                STEREO_LOG(
                    "FS_PATCH_IMAGE_FINAL_REJECT_UNEMITTED "
                    "result=%u "
                    "originalType=%u "
                    "replacementType=%u "
                    "sampledImage=%u",
                    w[2],
                    in[i + 1],
                    w[1],
                    w[3]);
                w[1] = in[i + 1];
            }
            STEREO_LOG(
                "FS_PATCH_IMAGE_EMIT result=%u type=%u sampledImage=%u",
                w[2],
                w[1],
                w[3]);
            sb_push_n(&ob, w, wc);
            if (w[1] < id_bound)
            {
                emitted_type[w[1]] = true;
            }
            i += wc;
            continue;
        }
        if (in_func &&
            (op == SpvOpImageQuerySizeLod || op == SpvOpImageQuerySize) &&
            wc >= 4)
        {
            STEREO_LOG(
                "FS_QUERYSIZE_SCAN image=%u load=%d",
                in[i + 3],
                fs_find_load(&s, in[i + 3]));
        }
        /*
         * OpImageQuerySizeLod
         *
         * Once a 2D image becomes a 2DArray image, ImageQuerySizeLod
         * returns ivec3 instead of ivec2.
         *
         * We keep only xy by inserting a VectorShuffle back to ivec2.
         */
        if (in_func &&
            (op == SpvOpImageQuerySizeLod || op == SpvOpImageQuerySize) &&
            wc >= 4)
        {
            uint32_t image_ssa = in[i + 3];
            uint32_t image_type = 0;
            uint32_t image_owner = 0;
            bool image_owner_known = fs_resolve_load_owner(&s, image_ssa, &image_owner);
            for (size_t scan = 5; scan < ob.n;)
            {
                uint32_t sw = ob.w[scan] >> 16;
                uint32_t sop = ob.w[scan] & 0xffffu;
                if (!sw || scan + sw > ob.n)
                    break;
                if ((sop == SpvOpLoad && sw >= 4 && ob.w[scan + 2] == image_ssa) || (sop == SpvOpImage && sw >= 4 && ob.w[scan + 2] == image_ssa))
                {
                    image_type = ob.w[scan + 1];
                    STEREO_LOG(
                        "FS_QSIZE_IMAGETYPE "
                        "image=%u "
                        "imageType=%u "
                        "imageOff=%zu",
                        image_ssa,
                        image_type,
                        scan);
                    break;
                }
                scan += sw;
            }
            int img_idx = -1;
            for (uint32_t ii = 0; ii < s.n_img; ++ii)
            {
                if (!image_owner_known)
                    continue;
                if (!s.images[ii].stereo)
                    continue;
                if (s.images[ii].dim != SpvDim2D)
                    continue;
                if (!s.images[ii].replacement_type)
                    continue;
                if (s.images[ii].replacement_type != image_type)
                    continue;
                img_idx = (int)ii;
                STEREO_LOG(
                    "FS_QSIZE_IMAGE_MATCH "
                    "image=%u "
                    "imageType=%u "
                    "sourceImage=%u "
                    "replacement=%u",
                    image_ssa,
                    image_type,
                    s.images[ii].id,
                    s.images[ii].replacement_type);
                break;
            }
            if (img_idx < 0)
            {
                STEREO_LOG(
                    "FS_QSIZE_NO_IMAGE_MATCH "
                    "image=%u "
                    "imageType=%u",
                    image_ssa,
                    image_type);
                sb_push_n(&ob, &in[i], wc);
                if (in[i + 1] < id_bound)
                {
                    emitted_type[in[i + 1]] = true;
                }
                i += wc;
                continue;
            }
            STEREO_LOG(
                "FS_QSIZE_RESOLVE "
                "image=%u "
                "imageType=%u "
                "replacement=%u",
                image_ssa,
                image_type,
                s.images[img_idx].replacement_type);
            if (image_type != s.images[img_idx].replacement_type)
            {
                STEREO_LOG(
                    "FS_QSIZE_TYPE_MISMATCH "
                    "image=%u "
                    "actualType=%u "
                    "expectedReplacement=%u",
                    image_ssa,
                    image_type,
                    s.images[img_idx].replacement_type);
            }
            /*
             * The stereo image replacement changes a 2D image into a 2D-array image.
             * OpImageQuerySize* therefore needs a 3-component integer result type:
             *   original 2D image       -> ivec2
             *   stereo 2D-array image   -> ivec3
             *
             * Keep the query instruction itself unchanged apart from its Result Type.
             */
            uint32_t *w = malloc(wc * sizeof(uint32_t));
            if (!w)
            {
                sb_push_n(&ob, &in[i], wc);
                if (in[i + 1] < id_bound)
                    emitted_type[in[i + 1]] = true;
                i += wc;
                continue;
            }
            memcpy(w, &in[i], wc * sizeof(uint32_t));
            uint32_t old_result_type = w[1];
            uint32_t old_result_id = w[2];
            uint32_t result_component_type = 0;
            for (size_t scan = 5; scan < in_c;)
            {
                uint32_t sw = in[scan] >> 16;
                uint32_t sop = in[scan] & 0xffffu;
                if (!sw || scan + sw > in_c)
                    break;
                if (sop == SpvOpTypeVector && sw >= 4 && in[scan + 1] == old_result_type && in[scan + 3] == 2)
                {
                    result_component_type = in[scan + 2];
                    break;
                }
                scan += sw;
            }
            uint32_t query_result_type = 0;
            uint32_t component_signedness = UINT32_MAX;
            if (result_component_type)
            {
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (!sw || scan + sw > in_c)
                        break;
                    if (sop == SpvOpTypeInt && sw >= 4 && in[scan + 1] == result_component_type)
                    {
                        component_signedness = in[scan + 3];
                        break;
                    }
                    scan += sw;
                }
            }
            if (component_signedness == 0)
                query_result_type = new_v3u_id;
            else if (component_signedness == 1)
                query_result_type = new_v3i_id;
            if (!query_result_type)
            {
                STEREO_LOG(
                    "FS_QSIZE_NO_MATCHING_V3_TYPE "
                    "result=%u "
                    "image=%u "
                    "oldResultType=%u "
                    "componentType=%u",
                    old_result_id,
                    w[3],
                    old_result_type,
                    result_component_type);
                sb_push_n(&ob, &in[i], wc);
                if (old_result_type < id_bound)
                {
                    emitted_type[old_result_type] = true;
                }
                free(w);
                i += wc;
                continue;
            }
            if (old_result_type == query_result_type)
            {
                sb_push_n(&ob, w, wc);
                if (w[1] < id_bound)
                {
                    emitted_type[w[1]] = true;
                }
                free(w);
                i += wc;
                continue;
            }
            uint32_t query_v3_id = samp_nid++;
            w[1] = query_result_type;
            w[2] = query_v3_id;
            STEREO_LOG(
                "FS_REWRITE_QUERYSIZE_V3 "
                "opcode=%s "
                "oldResultType=%u "
                "queryResultType=%u "
                "oldResult=%u "
                "queryResult=%u "
                "qsizeNidNext=%u "
                "image=%u",
                spv_op_name(op),
                old_result_type,
                query_result_type,
                old_result_id,
                query_v3_id,
                qsize_nid,
                w[3]);
            sb_push_n(&ob, w, wc);
            uint32_t shuffle[] = {
                (7u << 16) | SpvOpVectorShuffle,
                old_result_type,
                old_result_id,
                query_v3_id,
                query_v3_id,
                0,
                1
            };
            sb_push_n(&ob, shuffle, 7);
            if (old_result_type < id_bound)
            {
                emitted_type[old_result_type] = true;
            }
            if (query_v3_id < id_bound)
            {
                emitted_type[query_v3_id] = true;
            }
            free(w);
            i += wc;
            continue;
        }
        /* Patch OpSampledImage result type to match its image operand. */
        if (in_func && op == SpvOpSampledImage && wc == 5)
        {
            uint32_t image_id = in[i+3];
            uint32_t image_value_type = 0;
            for (size_t scan = 5; scan < ob.n;)
            {
                uint32_t sw = ob.w[scan] >> 16;
                uint32_t sop = ob.w[scan] & 0xffffu;
                if (!sw || scan + sw > ob.n)
                    break;
                if ((sop == SpvOpLoad || sop == SpvOpImage) && sw >= 4 && ob.w[scan+2] == image_id)
                {
                    image_value_type = ob.w[scan+1];
                    break;
                }
                scan += sw;
            }
            uint32_t matching_sampled_type = 0;
            if (image_value_type)
            {
                for (size_t scan = 5; scan < ob.n;)
                {
                    uint32_t sw = ob.w[scan] >> 16;
                    uint32_t sop = ob.w[scan] & 0xffffu;
                    if (!sw || scan + sw > ob.n)
                        break;
                    if (sop == SpvOpTypeSampledImage && sw >= 3 && ob.w[scan+2] == image_value_type)
                    {
                        matching_sampled_type = ob.w[scan+1];
                        break;
                    }
                    scan += sw;
                }
            }
            if (!matching_sampled_type && in[i+1] < id_bound)
            {
                uint32_t original_image_type = 0;
                for (uint32_t img = 0; img < s.n_img; ++img)
                {
                    if (s.images[img].replacement_type == image_value_type ||
                        s.images[img].replacement_runtime_array_type == image_value_type)
                    {
                        original_image_type = s.images[img].id;
                        break;
                    }
                }
                if (original_image_type)
                {
                    for (size_t scan = 5; scan < in_c;)
                    {
                        uint32_t sw = in[scan] >> 16;
                        uint32_t sop = in[scan] & 0xffffu;
                        if (!sw || scan + sw > in_c)
                            break;
                        if (sop == SpvOpTypeSampledImage && sw >= 3 && in[scan+2] == original_image_type)
                        {
                            matching_sampled_type = in[scan+1];
                            break;
                        }
                        scan += sw;
                    }
                }
            }
            if (matching_sampled_type != in[i+1])
            {
                STEREO_LOG(
                    "FS_SAMPLED_IMAGE_TYPE "
                    "result=%u "
                    "oldType=%u "
                    "image=%u "
                    "imageType=%u "
                    "sampler=%u "
                    "matchingType=%u",
                    in[i+2],
                    in[i+1],
                    image_id,
                    image_value_type,
                    in[i+4],
                    matching_sampled_type);
            }
            if (matching_sampled_type)
            {
                uint32_t w[5];
                memcpy(w, &in[i], sizeof(w));
                w[1] = matching_sampled_type;
                sb_push_n(&ob, w, 5);
                if (w[2] < id_bound)
                    emitted_type[w[2]] = true;
                i += wc;
                continue;
            }
            sb_push_n(&ob, &in[i], wc);
            if (in[i+2] < id_bound)
                emitted_type[in[i+2]] = true;
            i += wc;
            continue;
        }
        /* Extend OpImageFetch ivec2 -> ivec3(x,y,ViewIndex) */
        if (in_func && (op == SpvOpImageFetch || op == SpvOpImageRead) && wc >= 5)
        {
            //STEREO_LOG(
            //    "FS_FETCH opcode image=%u coord=%u result=%u",
            //    in[i+3],
            //    in[i+4],
            //    in[i+2]);
            //STEREO_LOG(
            //    "FS_FETCH_PATCH_ENTER image=%u result=%u",
            //    in[i+3],
            //    in[i+2]);
            uint32_t coord_id = in[i+4];
            uint32_t descriptor_var = 0;
            bool image_known = false;
            int load =
                fs_find_load(
                    &s,
                    in[i+3]);
            if (load >= 0)
            {
                descriptor_var =
                    s.loads[load].owner_var;
                image_known = true;
                //STEREO_LOG(
                //    "FS_FETCH_MATCH image=%u loadIndex=%d load=%u var=%u",
                //    in[i+3],
                //    load,
                //    s.loads[load].id,
                //    descriptor_var);
            }
            //STEREO_LOG(
            //    "FS_FETCH_PATCH_DECISION image=%u known=%u descriptor=%u",
            //    in[i+3],
            //    image_known,
            //    descriptor_var);
            //if (load >= 0)
            //{
            //    STEREO_LOG(
            //        "FS_FETCH_FOUND image=%u loadIndex=%d var=%u",
            //        in[i+3],
            //        load,
            //        s.loads[load].owner_var);
            //}
            //else
            //{
            //    STEREO_LOG(
            //        "FS_FETCH_UNKNOWN image=%u",
            //        in[i+3]);
            //}
            int vi = fs_var_index(&s, descriptor_var);
            STEREO_LOG(
                "FS_SAMPLE_PATCH_APPLY hash=%016llx image=%u descriptor=%u set=%u binding=%u",
                (unsigned long long)h,
                in[i+3],
                descriptor_var,
                (vi >= 0) ? s.vars[vi].set : 0xffffffffu,
                (vi >= 0) ? s.vars[vi].binding : 0xffffffffu);
            if (vi >= 0)
            {
                STEREO_LOG(
                    "FS_FETCH_VAR_INFO image=%u var=%u storage=%u type=%u set=%u binding=%u",
                    in[i+3],
                    descriptor_var,
                    s.vars[vi].storage,
                    s.vars[vi].type,
                    s.vars[vi].set,
                    s.vars[vi].binding);
            }
            STEREO_LOG(
                "FS_FETCH_DESCRIPTOR image=%u descriptorVar=%u set=%u binding=%u",
                in[i+3],
                descriptor_var,
                (vi >= 0) ? s.vars[vi].set : 0xffffffffu,
                (vi >= 0) ? s.vars[vi].binding : 0xffffffffu);
            if (in[i+3] == 47)
            {
                STEREO_LOG(
                    "FS_TRACE_IMAGE47 result=%u coord=%u",
                    in[i+2],
                    coord_id);
            }
            bool image_type_rewritten = false;
            uint32_t fetch_image_type = 0;
            uint32_t fetch_def_opcode = 0;
            uint32_t fetch_def_type = 0;
            for (size_t scan = 5; scan < ob.n;)
            {
                uint32_t sw = ob.w[scan] >> 16;
                uint32_t sop = ob.w[scan] & 0xffffu;
                if (sw == 0 || scan + sw > ob.n)
                    break;
                bool has_result_type =
                (sop == SpvOpLoad && sw >= 4) ||
                (sop == SpvOpImage && sw >= 4) ||
                (sop == SpvOpSampledImage && sw >= 5);
                if (has_result_type && ob.w[scan + 2] == in[i + 3])
                {
                    fetch_def_opcode = sop;
                    fetch_def_type = ob.w[scan + 1];
                    break;
                }
                scan += sw;
            }
            STEREO_LOG(
                "FS_FETCH_IMAGE_DEF "
                "image=%u "
                "opcode=%u "
                "resultType=%u",
                in[i+3],
                fetch_def_opcode,
                fetch_def_type);
            if (fetch_def_type)
            {
                if (fetch_def_opcode == SpvOpLoad ||
                    fetch_def_opcode == SpvOpImage)
                {
                    fetch_image_type = fetch_def_type;
                }
                else if (fetch_def_opcode == SpvOpSampledImage)
                {
                    uint32_t sampled_image_type = fetch_def_type;
                    for (size_t scan = 5; scan < ob.n;)
                    {
                        uint32_t sw = ob.w[scan] >> 16;
                        uint32_t sop = ob.w[scan] & 0xffffu;
                        if (sw == 0 || scan + sw > ob.n)
                            break;
                        if (sop == SpvOpTypeSampledImage &&
                            sw >= 3 &&
                            ob.w[scan + 1] == sampled_image_type)
                        {
                            fetch_image_type = ob.w[scan + 2];
                            break;
                        }
                        scan += sw;
                    }
                }
            }
            STEREO_LOG(
                "FS_FETCH_IMAGE_TYPE "
                "image=%u "
                "imageType=%u",
                in[i+3],
                fetch_image_type);
            bool fetch_stereo_attachment = fs_binding_is_stereo_attachment(&s, descriptor_var);
            uint32_t descriptor_image_type = (vi >= 0) ? fs_descriptor_image_type(in, in_c, s.vars[vi].type) : 0;
            STEREO_LOG(
                "FS_FETCH_DESCRIPTOR_IMAGE_TYPE image=%u descriptor=%u originalType=%u",
                in[i+3],
                descriptor_var,
                descriptor_image_type);
            for (uint32_t img = 0; img < s.n_img; ++img)
            {
                if (!image_known || !descriptor_image_type)
                    continue;
                if (!s.images[img].stereo)
                    continue;
                if (s.images[img].id != descriptor_image_type)
                    continue;
                if (s.images[img].owner_var != UINT32_MAX &&
                    s.images[img].owner_var != descriptor_var)
                    continue;
                if (!s.images[img].replacement_type)
                    continue;
                if (s.images[img].replacement_type != fetch_image_type)
                    continue;
                image_type_rewritten = true;
                STEREO_LOG(
                    "FS_FETCH_REWRITTEN_IMAGE "
                    "image=%u "
                    "descriptor=%u "
                    "imageType=%u "
                    "originalType=%u "
                    "replacementType=%u",
                    in[i+3],
                    descriptor_var,
                    fetch_image_type,
                    s.images[img].id,
                    s.images[img].replacement_type);
                break;
            }
            if (!fetch_stereo_attachment && !image_type_rewritten)
            {
                STEREO_LOG(
                    "FS_FETCH_SKIP_MONO image=%u descriptor=%u binding_not_stereo",
                    in[i+3],
                    descriptor_var);
                sb_push_n(&ob, &in[i], wc);
                if (in[i + 1] < id_bound)
                {
                    emitted_type[in[i + 1]] = true;
                }
                i += wc;
                continue;
            }
            if (!image_type_rewritten)
            {
                STEREO_LOG(
                    "FS_FETCH_SKIP_UNCONFIRMED image=%u descriptor=%u",
                    in[i+3],
                    descriptor_var);
                sb_push_n(&ob, &in[i], wc);
                if (in[i + 1] < id_bound)
                {
                    emitted_type[in[i + 1]] = true;
                }
                i += wc;
                continue;
            }
            STEREO_LOG(
                "FS_FETCH_PATCH hash=%016llx image=%u descriptor=%u set=%u binding=%u",
                (unsigned long long)h,
                in[i+3],
                descriptor_var,
                (vi >= 0) ? s.vars[vi].set : 0xffffffffu,
                (vi >= 0) ? s.vars[vi].binding : 0xffffffffu);
            STEREO_LOG(
                "FS_FETCH_OPCODE opcode=%u image=%u coord=%u result=%u",
                op,
                in[i+3],
                in[i+4],
                in[i+2]);
            STEREO_LOG(
                "FS_FETCH_STEREO_PATCH image=%u descriptorVar=%u coord=%u",
                in[i+3],
                descriptor_var,
                in[i+4]);
            fs_dump_descriptor_chain(
                &s,
                in,
                in_c,
                descriptor_var);
            uint32_t id_lv = samp_nid++;
            STEREO_LOG("FS_SAMPNID_ALLOC assigned=%u next=%u", id_lv, samp_nid);
            uint32_t id_x  = samp_nid++;
            STEREO_LOG("FS_SAMPNID_ALLOC assigned=%u next=%u", id_x, samp_nid);
            uint32_t id_y  = samp_nid++;
            STEREO_LOG("FS_SAMPNID_ALLOC assigned=%u next=%u", id_y, samp_nid);
            uint32_t id_c3 = samp_nid++;
            STEREO_LOG("FS_SAMPNID_ALLOC assigned=%u next=%u", id_c3, samp_nid);
            { uint32_t w[]={(4u<<16)|SpvOpLoad, new_vi_type, id_lv, new_vi_id};
              sb_push_n(&ob,w,4); }
            STEREO_LOG(
                "FS_VIEWINDEX_LOAD result=%u actualType=%u finalType=%u",
                id_lv,
                new_vi_type,
                new_int_id);
            uint32_t id_layer = id_lv;
            uint32_t coord_scalar_type = new_int_id;
            uint32_t coord_vector_type = new_v3i_id;
            uint32_t coord_type =
                fs_result_type_of(&s, in, in_c, coord_id);
            bool coord_is_uint =
                coord_type &&
                s.uint_id &&
                (coord_type == s.v2uint_id ||
                 coord_type == s.v3uint_id);
            if (coord_is_uint)
            {
                if (!new_v3u_id)
                    break;
                coord_scalar_type = s.uint_id;
                coord_vector_type = new_v3u_id;
                if (new_vi_type != s.uint_id)
                {
                    id_layer = samp_nid++;
                    STEREO_LOG("FS_SAMPNID_ALLOC assigned=%u next=%u", id_layer, samp_nid);
                    uint32_t w[] = {
                        (4u << 16) | SpvOpBitcast,
                        s.uint_id,
                        id_layer,
                        id_lv
                    };
                    sb_push_n(&ob, w, 4);
                }
            }
            else if (new_vi_type != new_int_id)
            {
                id_layer = samp_nid++;
                STEREO_LOG("FS_SAMPNID_ALLOC assigned=%u next=%u", id_layer, samp_nid);
                uint32_t w[] = {
                    (4u << 16) | SpvOpBitcast,
                    new_int_id,
                    id_layer,
                    id_lv
                };
                sb_push_n(&ob, w, 4);
            }
            STEREO_LOG(
                "FS_COORD_CONSTRUCT "
                "coord=%u "
                "coordType=%u "
                "scalar=%u "
                "vector=%u "
                "viewLoadType=%u "
                "layer=%u "
                "x=%u "
                "y=%u",
                coord_id,
                coord_type,
                coord_scalar_type,
                coord_vector_type,
                new_vi_type,
                id_layer,
                id_x,
                id_y);
            { uint32_t w[]={(5u<<16)|SpvOpCompositeExtract, coord_scalar_type, id_x, coord_id, 0};
              sb_push_n(&ob,w,5); }
            { uint32_t w[]={(5u<<16)|SpvOpCompositeExtract, coord_scalar_type, id_y, coord_id, 1};
              sb_push_n(&ob,w,5); }
            { uint32_t w[]={(6u<<16)|SpvOpCompositeConstruct, coord_vector_type, id_c3,
                            id_x, id_y, id_layer};
              sb_push_n(&ob,w,6); }
            sb_push(&ob, in[i]);
            sb_push(&ob, in[i+1]);
            sb_push(&ob, in[i+2]);
            sb_push(&ob, in[i+3]);
            sb_push(&ob, id_c3);
            if (wc > 5)
                sb_push_n(&ob, &in[i+5], wc - 5);
            STEREO_LOG(
                "FS_FETCH_PATCHED "
                "result=%u "
                "image=%u "
                "coordOld=%u "
                "coordNew=%u",
                in[i + 2],
                in[i + 3],
                coord_id,
                id_c3);
            STEREO_LOG(
                "FS_FETCH_PATCH_DONE image=%u newCoord=%u",
                in[i+3],
                id_c3);
            i += wc;
            continue;
        }
        if (op == SpvOpConstantComposite && wc >= 4)
        {
            bool has_spec_constant = false;
            for (uint32_t operand = 3; operand < wc; ++operand)
            {
                uint32_t constituent = in[i + operand];
                for (size_t scan = 5; scan < in_c;)
                {
                    uint32_t sw = in[scan] >> 16;
                    uint32_t sop = in[scan] & 0xffffu;
                    if (sw == 0 || scan + sw > in_c)
                        break;
                    if (sw >= 3 && in[scan + 2] == constituent && (sop == SpvOpSpecConstantTrue || sop == SpvOpSpecConstantFalse || sop == SpvOpSpecConstant || sop == SpvOpSpecConstantComposite || sop == SpvOpSpecConstantOp))
                    {
                        has_spec_constant = true;
                        break;
                    }
                    scan += sw;
                }
                if (has_spec_constant)
                    break;
            }
            if (has_spec_constant)
            {
                uint32_t w = ((wc << 16) | SpvOpSpecConstantComposite);
                sb_push(&ob, w);
                sb_push_n(&ob, &in[i + 1], wc - 1);
                i += wc;
                continue;
            }
        }
        if (op >= SpvOpImageSampleImplicitLod &&
            op <= SpvOpImageSampleProjDrefExplicitLod)
        {
            STEREO_LOG(
                "FS_SAMPLE_NOT_PATCHED "
                "opcode=%s "
                "resultType=%u "
                "result=%u "
                "sampledImage=%u "
                "coord=%u",
                spv_op_name(op),
                (wc >= 2) ? in[i + 1] : 0,
                (wc >= 3) ? in[i + 2] : 0,
                (wc >= 4) ? in[i + 3] : 0,
                (wc >= 5) ? in[i + 4] : 0);
        }
        sb_push_n(&ob, &in[i], wc);
        if (in[i + 1] < id_bound)
        {
            emitted_type[in[i + 1]] = true;
        }
        i += wc;
    }
    if (nid > samp_nid)
        samp_nid = nid;
    ob.w[3] = samp_nid;
    *out   = ob.w;
    *out_c = ob.n;
    STEREO_LOG("FS patched: %u 2D img types→arr, %u samples extended, bound %u→%u",
               s.n_img, n_patches, in[3], ob.w[3]);
    STEREO_LOG(
        "FS_PATCH_DONE hash=%016llx words=%zu new_words=%zu",
        (unsigned long long)hash_spv(in, in_c),
        in_c,
        ob.n);
    STEREO_LOG(
        "FS_FINAL_BOUND old=%u new=%u nid=%u samp_nid=%u qsize_nid=%u",
        in[3],
        ob.w[3],
        nid,
        samp_nid,
        qsize_nid);
    STEREO_LOG("FS_PATCH_DONE");
    return true;
}

static uint32_t
rt_spv_value_type(
    const uint32_t *w,
    size_t words,
    uint32_t value_id)
{
    if (!w || !value_id)
        return 0;
    for (size_t i = 5; i < words;)
    {
        uint32_t op = w[i] & 0xffffu;
        uint32_t wc = w[i] >> 16;
        if (!wc || i + wc > words)
            break;
        bool has_result =
            op == SpvOpVariable ||
            op == SpvOpLoad ||
            op == SpvOpImage ||
            op == SpvOpFunctionParameter ||
            op == SpvOpFunctionCall ||
            op == SpvOpAccessChain ||
            op == SpvOpInBoundsAccessChain ||
            op == SpvOpCompositeConstruct ||
            op == SpvOpCompositeExtract ||
            op == SpvOpCompositeInsert ||
            op == SpvOpVectorShuffle ||
            op == SpvOpCopyObject ||
            op == SpvOpBitcast ||
            op == SpvOpUConvert ||
            op == SpvOpSConvert ||
            op == SpvOpConvertUToF ||
            op == SpvOpConvertSToF ||
            op == SpvOpFConvert ||
            op == SpvOpPhi ||
            op == SpvOpSelect ||
            op == SpvOpExtInst;
        if (has_result && wc >= 3 && w[i + 2] == value_id)
            return w[i + 1];
        i += wc;
    }
    return 0;
}

static bool
rt_spv_is_storage_image_2d(
    const uint32_t *w,
    size_t words,
    uint32_t type_id)
{
    if (!w || !type_id)
        return false;
    for (size_t i = 5; i < words;)
    {
        uint32_t op = w[i] & 0xffffu;
        uint32_t wc = w[i] >> 16;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpTypeImage && wc >= 9 &&
            w[i + 1] == type_id &&
            w[i + 3] == SpvDim2D &&
            w[i + 5] == 0 &&
            w[i + 6] == 0 &&
            w[i + 7] == 2)
            return true;
        i += wc;
    }
    return false;
}

static bool
rt_spv_storage_image_has_2d_access(
    const uint32_t *w,
    size_t words,
    uint32_t image_type,
    uint32_t int_type,
    uint32_t uint_type)
{
    if (!w || !image_type)
        return false;
    bool found = false;
    for (size_t i = 5; i < words;)
    {
        uint32_t op = w[i] & 0xffffu;
        uint32_t wc = w[i] >> 16;
        if (!wc || i + wc > words)
            break;
        uint32_t image_id = 0;
        uint32_t coord_id = 0;
        if (op == SpvOpImageWrite && wc >= 4)
        {
            image_id = w[i + 1];
            coord_id = w[i + 2];
        }
        else if (op == SpvOpImageRead && wc >= 5)
        {
            image_id = w[i + 3];
            coord_id = w[i + 4];
        }
        if (image_id &&
            rt_spv_value_type(w, words, image_id) == image_type)
        {
            uint32_t coord_type = rt_spv_value_type(w, words, coord_id);
            bool coord_supported = false;
            for (size_t j = 5; j < words;)
            {
                uint32_t jop = w[j] & 0xffffu;
                uint32_t jwc = w[j] >> 16;
                if (!jwc || j + jwc > words)
                    break;
                if (jop == SpvOpTypeVector && jwc >= 4 &&
                    w[j + 1] == coord_type &&
                    w[j + 3] == 2 &&
                    (w[j + 2] == int_type || w[j + 2] == uint_type))
                {
                    coord_supported = true;
                    break;
                }
                j += jwc;
            }
            if (!coord_supported)
                return false;
            found = true;
        }
        i += wc;
    }
    return found;
}

static uint32_t
rt_spv_trace_ray_store_value(
    const uint32_t *w,
    size_t words,
    size_t trace_index,
    uint32_t operand)
{
    if (!w || !trace_index || trace_index + operand >= words)
        return 0;
    uint32_t value = w[trace_index + operand];
    uint32_t pointer = 0;
    for (uint32_t pass = 0; pass < 4; ++pass)
    {
        bool found = false;
        for (size_t i = 5; i < words;)
        {
            uint32_t op = w[i] & 0xffffu;
            uint32_t wc = w[i] >> 16;
            if (!wc || i + wc > words)
                break;
            if (wc >= 3 && w[i + 2] == value)
            {
                if (op == SpvOpVectorShuffle && wc >= 5)
                {
                    value = w[i + 3];
                    found = true;
                    break;
                }
                if (op == SpvOpCopyObject && wc >= 4)
                {
                    value = w[i + 3];
                    found = true;
                    break;
                }
                if (op == SpvOpLoad && wc >= 4)
                {
                    pointer = w[i + 3];
                    found = true;
                    break;
                }
            }
            i += wc;
        }
        if (pointer || !found)
            break;
    }
    if (!pointer)
        return 0;
    uint32_t stored_value = 0;
    for (size_t i = 5; i < words;)
    {
        uint32_t op = w[i] & 0xffffu;
        uint32_t wc = w[i] >> 16;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpStore && wc >= 3 && w[i + 1] == pointer)
            stored_value = w[i + 2];
        i += wc;
    }
    return stored_value;
}

static bool
rt_spv_launch_z0_is_left(
    const uint32_t *w,
    size_t words,
    uint32_t launch_id_var)
{
    if (!w || !launch_id_var)
        return false;
    uint32_t launch_load = 0;
    for (size_t i = 5; i < words;)
    {
        uint32_t op = w[i] & 0xffffu;
        uint32_t wc = w[i] >> 16;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpLoad && wc >= 4 && w[i + 3] == launch_id_var)
            launch_load = w[i + 2];
        i += wc;
    }
    if (!launch_load)
        return false;
    uint32_t launch_z = 0;
    for (size_t i = 5; i < words;)
    {
        uint32_t op = w[i] & 0xffffu;
        uint32_t wc = w[i] >> 16;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpCompositeExtract && wc >= 5 &&
            w[i + 3] == launch_load && w[i + 4] == 2)
            launch_z = w[i + 2];
        i += wc;
    }
    if (!launch_z)
        return false;
    uint32_t eye_condition = 0;
    for (size_t i = 5; i < words;)
    {
        uint32_t op = w[i] & 0xffffu;
        uint32_t wc = w[i] >> 16;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpIEqual && wc >= 5)
        {
            uint32_t other = 0;
            if (w[i + 3] == launch_z)
                other = w[i + 4];
            else if (w[i + 4] == launch_z)
                other = w[i + 3];
            if (other)
            {
                for (size_t j = 5; j < words;)
                {
                    uint32_t jop = w[j] & 0xffffu;
                    uint32_t jwc = w[j] >> 16;
                    if (!jwc || j + jwc > words)
                        break;
                    if (jop == SpvOpConstant && jwc >= 4 &&
                        w[j + 2] == other && w[j + 3] == 0)
                    {
                        eye_condition = w[i + 2];
                        break;
                    }
                    j += jwc;
                }
            }
        }
        i += wc;
    }
    if (!eye_condition)
        return false;
    for (size_t i = 5; i < words;)
    {
        uint32_t op = w[i] & 0xffffu;
        uint32_t wc = w[i] >> 16;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpSelect && wc >= 6 && w[i + 3] == eye_condition)
        {
            uint32_t first_id = w[i + 4];
            uint32_t second_id = w[i + 5];
            uint32_t first_bits = 0;
            uint32_t second_bits = 0;
            bool first_found = false;
            bool second_found = false;
            for (size_t j = 5; j < words;)
            {
                uint32_t jop = w[j] & 0xffffu;
                uint32_t jwc = w[j] >> 16;
                if (!jwc || j + jwc > words)
                    break;
                if (jop == SpvOpConstant && jwc >= 4)
                {
                    if (w[j + 2] == first_id)
                    {
                        first_bits = w[j + 3];
                        first_found = true;
                    }
                    if (w[j + 2] == second_id)
                    {
                        second_bits = w[j + 3];
                        second_found = true;
                    }
                }
                j += jwc;
            }
            if (first_found && second_found)
            {
                float first_value = 0.0f;
                float second_value = 0.0f;
                memcpy(&first_value, &first_bits, sizeof(first_value));
                memcpy(&second_value, &second_bits, sizeof(second_value));
                return first_value < second_value;
            }
        }
        i += wc;
    }
    return false;
}
static bool
spirv_patch_stereo_raygen(
    const uint32_t *in,
    size_t in_c,
    uint32_t **out,
    size_t *out_c,
    float lo,
    float ro,
    float conv,
    int projection_mode)
{
    if (!in || in_c < 5 || in[0] != SPIRV_MAGIC || !out || !out_c)
        return false;
    *out = NULL;
    *out_c = 0;
    uint64_t spv_hash = hash_spv(in, in_c);
    STEREO_LOG("RT_CLASSIFY hash=%016llx words=%zu", (unsigned long long)spv_hash, in_c);
    if (stereo_skip_shader_patch(spv_hash))
    {
        STEREO_LOG("RT_SKIP_SHADER_PATCH hash=%016llx", (unsigned long long)spv_hash);
        return false;
    }
    uint32_t bound = in[3];
    uint32_t launch_id_var = 0;
    uint32_t launch_id_load = 0;
    uint32_t image_type = 0;
    uint32_t image_read_coord = 0;
    uint32_t image_write_coord = 0;
    uint32_t float_zero = 0;
    uint32_t int_type = 0;
    uint32_t uint_type = 0;
    uint32_t float_type = 0;
    uint32_t bool_type = 0;
    uint32_t v2int_type = 0;
    uint32_t v3uint_type = 0;
    uint32_t v4float_type = 0;
    uint32_t v3float_type = 0;
    uint32_t v3int_type = 0;
    uint32_t first_function = 0;
    uint32_t first_function_id = 0;
    uint32_t current_function_id = 0;
    uint32_t raygen_function_id = 0;
    uint32_t origin_function_id = 0;
    uint32_t ray_ndc_function_id = 0;
    uint32_t trace_function_id = 0;
    uint32_t image_texel_type = 0;
    uint32_t origin_vec = 0;
    uint32_t origin_vec_type = 0;
    uint32_t origin_vec_components = 0;
    uint32_t ray_ndc_result_type = 0;
    uint32_t ray_ndc_components = 0;
    uint32_t origin_mat = 0;
    uint32_t origin_mtv = 0;
    uint32_t origin_op = 0;
    uint32_t origin_result = 0;
    uint32_t origin_var = 0;
    uint32_t ray_ndc_vec = 0;
    uint32_t ray_ndc_mat = 0;
    uint32_t ray_ndc_mtv = 0;
    uint32_t matrix_times_vector_count = 0;
    uint32_t trace_ray_count = 0;
    uint32_t first_trace_ray = 0;
    uint32_t first_label = 0;
    for (size_t i = 5; i < in_c;)
    {
        uint32_t op = in[i] & 0xffffu;
        uint32_t wc = in[i] >> 16;
        if (!wc || i + wc > in_c)
        {
        STEREO_LOG("RT_PATCH_SCAN_BAD i=%zu op=%u wc=%u words=%zu", i, op, wc, in_c);
        return false;
        }
        if (op == SpvOpEntryPoint && wc >= 4 && in[i + 1] == SpvExecutionModelRayGenerationKHR && !raygen_function_id)
            raygen_function_id = in[i + 2];
        if (in[i + 1] >= bound && in[i + 1] <= bound + 32)
            STEREO_LOG("RT_PATCH_HIGH_OPERAND i=%zu op=%u word1=%u wc=%u", i, op, in[i + 1], wc);
        if (wc >= 3 && in[i + 2] >= bound && in[i + 2] <= bound + 32)
            STEREO_LOG("RT_PATCH_HIGH_OPERAND2 i=%zu op=%u word2=%u wc=%u", i, op, in[i + 2], wc);
        if (op == SpvOpDecorate &&
            wc >= 4 &&
            in[i + 2] == SpvDecorationBuiltIn &&
            in[i + 3] == SpvBuiltInLaunchIdKHR)
        {
            launch_id_var = in[i + 1];
        }
        else if (op == SpvOpTypeInt && wc >= 4)
        {
            if (in[i + 2] == 32 && in[i + 3] == 0)
                uint_type = in[i + 1];
            else if (in[i + 2] == 32 && in[i + 3] == 1)
                int_type = in[i + 1];
        }
        else if (op == SpvOpTypeFloat && wc >= 3)
        {
            if (in[i + 2] == 32)
                float_type = in[i + 1];
        }
        else if (op == SpvOpTypeBool && wc >= 2)
        {
            bool_type = in[i + 1];
        }
        else if (op == SpvOpTypeVector && wc >= 4)
        {
            if (in[i + 2] == int_type && in[i + 3] == 2)
                v2int_type = in[i + 1];
            if (in[i + 2] == int_type && in[i + 3] == 3 && !v3int_type)
                v3int_type = in[i + 1];
            if (in[i + 2] == uint_type && in[i + 3] == 3)
                v3uint_type = in[i + 1];
            if (in[i + 2] == float_type && in[i + 3] == 3)
                v3float_type = in[i + 1];
            if (in[i + 2] == float_type && in[i + 3] == 4)
                v4float_type = in[i + 1];
        }
        else if (op == SpvOpTypeImage &&
            wc >= 9 &&
            in[i + 3] == SpvDim2D &&
            in[i + 5] == 0 &&
            in[i + 6] == 0 &&
            in[i + 7] == 2)
        {
            image_type = in[i + 1];
            image_texel_type = in[i + 2];
        }
        else if (op == SpvOpConstant &&
            wc >= 4 &&
            in[i + 1] == float_type &&
            in[i + 3] == 0 &&
            !float_zero)
        {
            float_zero = in[i + 2];
        }
        else if (op == SpvOpLoad &&
            wc >= 4 &&
            launch_id_var &&
            in[i + 3] == launch_id_var)
        {
            launch_id_load = in[i + 2];
        }
        else if (op == SpvOpTraceRayKHR && wc >= 12)
        {
            trace_ray_count++;
            if (!first_trace_ray)
            {
                first_trace_ray = (uint32_t)i;
                trace_function_id = current_function_id;
            }
        }
        else if (op == SpvOpImageRead && wc >= 5)
        {
            if (!image_read_coord)
                image_read_coord = in[i + 4];
        }
        else if (op == SpvOpImageWrite && wc >= 4)
        {
            if (!image_write_coord)
                image_write_coord = in[i + 2];
        }
        else if ((op == SpvOpMatrixTimesVector || op == SpvOpVectorTimesMatrix) && wc >= 5 && current_function_id == raygen_function_id)
        {
            matrix_times_vector_count++;
            STEREO_LOG(
                "RT_PATCH_MTV index=%u i=%zu result=%u type=%u mat=%u vec=%u",
                matrix_times_vector_count,
                i,
                in[i + 2],
                in[i + 1],
                in[i + 3],
                in[i + 4]);
            if (matrix_times_vector_count == 1)
            {
                origin_mtv = (uint32_t)i;
                origin_function_id = current_function_id;
                origin_op = op;
                origin_mat = (op == SpvOpMatrixTimesVector) ? in[i + 3] : in[i + 4];
                origin_vec = (op == SpvOpMatrixTimesVector) ? in[i + 4] : in[i + 3];
                origin_result = in[i + 2];
            }
            else if (matrix_times_vector_count == 2)
            {
                ray_ndc_mtv = (uint32_t)i;
                ray_ndc_function_id = current_function_id;
                ray_ndc_mat = (op == SpvOpMatrixTimesVector) ? in[i + 3] : in[i + 4];
                ray_ndc_vec = (op == SpvOpMatrixTimesVector) ? in[i + 4] : in[i + 3];
            }
        }
        else if (op == SpvOpStore &&
            wc >= 3 &&
            origin_result &&
            in[i + 2] == origin_result &&
            !origin_var)
        {
            origin_var = in[i + 1];
            STEREO_LOG(
                "RT_PATCH_ORIGIN_STORE i=%zu origin_var=%u origin_result=%u",
                i,
                origin_var,
                origin_result);
        }
        else if (op == SpvOpFunction)
        {
            current_function_id = wc >= 3 ? in[i + 2] : 0;
            if (!first_function && current_function_id == raygen_function_id)
            {
                first_function = (uint32_t)i;
                first_function_id = current_function_id;
            }
        }
        else if (op == SpvOpFunctionEnd)
        {
            current_function_id = 0;
        }
        else if (op == SpvOpLabel && first_function && !first_label)
        {
            first_label = (uint32_t)i;
        }
        i += wc;
        }
        if (first_trace_ray)
        {
            uint32_t trace_direction_value = rt_spv_trace_ray_store_value(in, in_c, first_trace_ray, 9);
            if (trace_direction_value)
            {
                uint32_t scan_function_id = 0;
                for (size_t j = 5; j < in_c;)
                {
                    uint32_t jop = in[j] & 0xffffu;
                    uint32_t jwc = in[j] >> 16;
                    if (!jwc || j + jwc > in_c)
                        break;
                    if (jop == SpvOpFunction)
                        scan_function_id = jwc >= 3 ? in[j + 2] : 0;
                    else if ((jop == SpvOpMatrixTimesVector || jop == SpvOpVectorTimesMatrix) && jwc >= 5 && in[j + 2] == trace_direction_value)
                    {
                        ray_ndc_mtv = (uint32_t)j;
                        ray_ndc_function_id = scan_function_id;
                        ray_ndc_mat = jop == SpvOpMatrixTimesVector ? in[j + 3] : in[j + 4];
                        ray_ndc_vec = jop == SpvOpMatrixTimesVector ? in[j + 4] : in[j + 3];
                        break;
                    }
                    else if (jop == SpvOpFunctionEnd)
                        scan_function_id = 0;
                    j += jwc;
                }
            }
        }
        for (size_t j = 5; j < in_c;)
        {
            uint32_t jop = in[j] & 0xffffu;
            uint32_t jwc = in[j] >> 16;
            if (!jwc || j + jwc > in_c)
                break;
            if (jop == SpvOpTypeVector && jwc >= 4)
            {
                if (in[j + 2] == int_type)
                {
                    if (in[j + 3] == 2) v2int_type = in[j + 1];
                    if (in[j + 3] == 3) v3int_type = in[j + 1];
                }
                if (in[j + 2] == uint_type && in[j + 3] == 3) v3uint_type = in[j + 1];
                if (in[j + 2] == float_type)
                {
                    if (in[j + 3] == 3) v3float_type = in[j + 1];
                    if (in[j + 3] == 4) v4float_type = in[j + 1];
                }
            }
            j += jwc;
        }
        if (origin_vec)
        {
            for (size_t j = 5; j < in_c;)
            {
                uint32_t jop = in[j] & 0xffffu;
                uint32_t jwc = in[j] >> 16;
                if (!jwc || j + jwc > in_c)
                    break;
                if (jwc >= 3 &&
                    in[j + 2] == origin_vec &&
                    (jop == SpvOpLoad ||
                     jop == SpvOpConstantComposite ||
                     jop == SpvOpMatrixTimesVector ||
                     jop == SpvOpVectorTimesMatrix ||
                     jop == SpvOpCompositeConstruct ||
                     jop == SpvOpCompositeExtract ||
                     jop == SpvOpCompositeInsert ||
                     jop == SpvOpFunctionParameter ||
                     jop == SpvOpFunctionCall ||
                     jop == SpvOpCopyObject ||
                     jop == SpvOpAccessChain ||
                     jop == SpvOpVectorShuffle ||
                     jop == SpvOpPhi ||
                     jop == SpvOpSelect ||
                     jop == SpvOpExtInst))
                {
                    origin_vec_type = in[j + 1];
                    break;
                }
                j += jwc;
            }
        }
        if (ray_ndc_mtv)
            ray_ndc_result_type = in[ray_ndc_mtv + 1];
        for (size_t j = 5; j < in_c;)
        {
            uint32_t jop = in[j] & 0xffffu;
            uint32_t jwc = in[j] >> 16;
            if (!jwc || j + jwc > in_c)
                break;
            if (jop == SpvOpTypeVector && jwc >= 4)
            {
                if (in[j + 1] == origin_vec_type)
                    origin_vec_components = in[j + 3];
                if (in[j + 1] == ray_ndc_result_type)
                    ray_ndc_components = in[j + 3];
            }
            j += jwc;
        }
        bool trace_ray_fallback = first_trace_ray != 0 &&
            (matrix_times_vector_count < 2 ||
             !origin_var ||
             origin_function_id != first_function_id ||
             ray_ndc_function_id != first_function_id ||
             trace_function_id != first_function_id);
        bool image_patchable = image_type &&
            (image_read_coord || image_write_coord);
        bool launch_z0_is_left =
            rt_spv_launch_z0_is_left(in, in_c, launch_id_var);
        STEREO_LOG("RT_PATCH_EYE_CONVENTION launch_z0=%s detected=%u",
            launch_z0_is_left ? "left" : "right",
            launch_z0_is_left);
    STEREO_LOG("RT_PATCH_ID_BOUND header=%u trace_rays=%u fallback=%u", bound, trace_ray_count, trace_ray_fallback);
        if (!launch_id_var ||
        !first_function ||
        !first_label ||
        !int_type ||
        !uint_type ||
        !float_type ||
        !v3uint_type ||
        (!trace_ray_fallback &&
         (!origin_mtv || !origin_vec || !origin_vec_type ||
          !origin_vec_components || !origin_var ||
          !ray_ndc_mtv || !ray_ndc_vec ||
          !ray_ndc_result_type || !ray_ndc_components)) ||
        (trace_ray_fallback && !v3float_type))
    {
        STEREO_LOG(
            "RT_PATCH_REJECT_FLAGS launch=%u launch_load=%u image_type=%u image_read_coord=%u image_write_coord=%u first_function=%u int=%u uint=%u float=%u bool=%u v2int=%u v3int=%u v3uint=%u v4float=%u texel=%u float_zero=%u origin_vec=%u origin_mtv=%u origin_var=%u ray_ndc_vec=%u ray_ndc_mtv=%u mtv_count=%u",
            !launch_id_var,
            !launch_id_load,
            !image_type,
            !image_read_coord,
            !image_write_coord,
            !first_function,
            !int_type,
            !uint_type,
            !float_type,
            !bool_type,
            !v2int_type,
            !v3int_type,
            !v3uint_type,
            !v4float_type,
            !image_texel_type,
            !float_zero,
            !origin_vec,
            !origin_mtv,
            !origin_var,
            !ray_ndc_vec,
            !ray_ndc_mtv,
            matrix_times_vector_count);
        STEREO_LOG(
            "RT_PATCH_REJECT_VALUES launch=%u launch_load=%u image_type=%u image_write_coord=%u first_function=%u first_label=%u int=%u uint=%u float=%u bool=%u v2int=%u v3uint=%u v4float=%u texel=%u float_zero=%u origin_vec=%u origin_mtv=%u origin_var=%u ray_ndc_vec=%u ray_ndc_mat=%u mtv_count=%u",
            launch_id_var,
            launch_id_load,
            image_type,
            image_write_coord,
            first_function,
            first_label,
            int_type,
            uint_type,
            float_type,
            bool_type,
            v2int_type,
            v3uint_type,
            v4float_type,
            image_texel_type,
            float_zero,
            origin_vec,
            origin_mtv,
            origin_var,
            ray_ndc_vec,
            ray_ndc_mat,
            matrix_times_vector_count);
        return false;
    }
    STEREO_LOG(
        "RT_PATCH_LAYOUT trace=%u trace_wc=%u image_write_coord=%u launch_load=%u origin_vec=%u origin_mat=%u ray_ndc_vec=%u ray_ndc_mat=%u projection_mode=%d lo=%+.9f ro=%+.9f conv=%+.9f",
        0u,
        0u,
        image_write_coord,
        launch_id_load,
        origin_vec,
        origin_mat,
        ray_ndc_vec,
        ray_ndc_mat,
        projection_mode,
        lo,
        ro,
        conv);
    for (size_t d = 5; d < in_c;)
    {
        uint32_t dop = in[d] & 0xffffu;
        uint32_t dwc = in[d] >> 16;
        if (!dwc || d + dwc > in_c)
            break;
        if (dop == SpvOpTraceRayKHR || dop == SpvOpImageWrite || dop == SpvOpMatrixTimesVector || dop == SpvOpVectorTimesMatrix)
            STEREO_LOG("RT_PATCH_INSTR i=%zu op=%u wc=%u", d, dop, dwc);
        d += dwc;
    }
    STEREO_LOG("RT_PATCH_ID_ALLOC header_bound=%u", bound);
    uint32_t generated_id_base = bound;
    uint32_t generated_id = generated_id_base;
    uint32_t stereo_launch_load = generated_id++;
    if (!v3int_type)
        v3int_type = generated_id++;
    uint32_t new_bool_type = bool_type;
    if (!new_bool_type)
        new_bool_type = generated_id++;
    uint32_t coord_z_u = generated_id++;
    uint32_t eye_is_left = generated_id++;
    uint32_t selected_offset = generated_id++;
    uint32_t left_const = generated_id++;
    uint32_t right_const = generated_id++;
    uint32_t conv_const = generated_id++;
    uint32_t uint_zero_const = generated_id++;
    uint32_t ray_ndc_raw = generated_id++;
    uint32_t inv_p00 = generated_id++;
    uint32_t eye_product = generated_id++;
    uint32_t eye_shift = generated_id++;
    uint32_t eye_origin = generated_id++;
    uint32_t new_origin = generated_id++;
    uint32_t ray_x = generated_id++;
    uint32_t ray_y = generated_id++;
    uint32_t ray_z = generated_id++;
    uint32_t ray_w = generated_id++;
    uint32_t ray_conv = generated_id++;
    uint32_t ray_new_x = generated_id++;
    bound = generated_id;
    STEREO_LOG("RT_PATCH_ID_ALLOC header_bound=%u v3int=%u bool=%u reused_v3int=%u reused_bool=%u", bound, v3int_type, new_bool_type, v3int_type < generated_id_base, bool_type != 0);
    STEREO_LOG("RT_PATCH_ID_RANGE base=%u end=%u", generated_id_base, bound - 1);
    uint32_t type_vec3[] = {
        (4u << 16) | SpvOpTypeVector,
        v3int_type,
        int_type,
        3
    };
    uint32_t c_left[] = {
    (4u << 16) | SpvOpConstant,
    float_type,
    left_const,
    0
    };
    uint32_t c_right[] = {
    (4u << 16) | SpvOpConstant,
    float_type,
    right_const,
    0
    };
    uint32_t c_conv[] = {
        (4u << 16) | SpvOpConstant,
        float_type,
        conv_const,
        0
    };
    uint32_t c_uint_zero[] = {
        (4u << 16) | SpvOpConstant,
        uint_type,
        uint_zero_const,
        0
    };
    uint32_t launch_z[] = {
    (5u << 16) | SpvOpCompositeExtract,
    uint_type,
    coord_z_u,
    stereo_launch_load,
    2
    };
    uint32_t left_test[] = {
        (5u << 16) | SpvOpIEqual,
        new_bool_type,
        eye_is_left,
        coord_z_u,
        uint_zero_const
    };
    uint32_t select[] = {
    (6u << 16) | SpvOpSelect,
    float_type,
    selected_offset,
    eye_is_left,
    launch_z0_is_left ? left_const : right_const,
    launch_z0_is_left ? right_const : left_const
    };
    uint32_t stereo_launch[] = {
        (4u << 16) | SpvOpLoad,
        v3uint_type,
        stereo_launch_load,
        launch_id_var
    };
    float f_left = lo;
    float f_right = ro;
    float f_conv = conv;
    memcpy(&c_left[3], &f_left, sizeof(f_left));
    memcpy(&c_right[3], &f_right, sizeof(f_right));
    memcpy(&c_conv[3], &f_conv, sizeof(f_conv));
    SpvBuf ob;
    sb_init(&ob, in_c + 256);
    sb_push_n(&ob, in, 5);
    size_t first_function_pos = first_function;
    size_t stereo_insert_pos = 0;
    for (size_t s = first_label; s < in_c;)
    {
        uint32_t sop = in[s] & 0xffffu;
        uint32_t swc = in[s] >> 16;
        if (!swc || s + swc > in_c)
        {
            STEREO_LOG("RT_PATCH_VAR_SCAN_BAD i=%zu op=%u wc=%u words=%zu", s, sop, swc, in_c);
            sb_free(&ob);
            return false;
        }
        if (s == first_label)
        {
            s += swc;
            continue;
        }
        if (sop != SpvOpVariable)
        {
            stereo_insert_pos = s;
            break;
        }
        s += swc;
    }
    if (!stereo_insert_pos)
    {
        STEREO_LOG("RT_PATCH_VAR_SCAN_FAIL first_label=%u", first_label);
        sb_free(&ob);
        return false;
    }
    STEREO_LOG("RT_PATCH_VAR_INSERT label=%u insert=%zu", first_label, stereo_insert_pos);
    for (size_t i = 5; i < in_c;)
    {
        if (i == first_function_pos)
        {
            if (v3int_type >= generated_id_base)
                sb_push_n(&ob, type_vec3, 4);
            if (!bool_type)
            {
                uint32_t type_bool[] = {
                    (2u << 16) | SpvOpTypeBool,
                    new_bool_type
                };
                sb_push_n(&ob, type_bool, 2);
            }
            sb_push_n(&ob, c_left, 4);
            sb_push_n(&ob, c_right, 4);
            sb_push_n(&ob, c_conv, 4);
            sb_push_n(&ob, c_uint_zero, 4);
        }
        uint32_t op = in[i] & 0xffffu;
        uint32_t wc = in[i] >> 16;
        if (!wc || i + wc > in_c)
        {
            STEREO_LOG("RT_PATCH_EMIT_BAD i=%zu op=%u wc=%u words=%zu", i, op, wc, in_c);
            sb_free(&ob);
            return false;
        }
        if (i == stereo_insert_pos)
        {
            sb_push_n(&ob, stereo_launch, 4);
            sb_push_n(&ob, launch_z, 5);
            sb_push_n(&ob, left_test, 5);
            sb_push_n(&ob, select, 6);
        }
        if (image_patchable &&
            op == SpvOpTypeImage &&
            wc >= 9 &&
            in[i + 3] == SpvDim2D &&
            in[i + 5] == 0 &&
            in[i + 6] == 0 &&
            in[i + 7] == 2 &&
            rt_spv_storage_image_has_2d_access(
                in,
                in_c,
                in[i + 1],
                int_type,
                uint_type))
        {
            sb_push_n(&ob, &in[i], wc);
            ob.w[ob.n - wc + 5] = 1;
            i += wc;
            continue;
        }
        if (!trace_ray_fallback && (op == SpvOpMatrixTimesVector || op == SpvOpVectorTimesMatrix) &&
            i == origin_mtv)
        {
            sb_push_n(&ob, &in[i], wc);
            i += wc;
            continue;
        }
        if (!trace_ray_fallback && (op == SpvOpMatrixTimesVector || op == SpvOpVectorTimesMatrix) &&
            i == ray_ndc_mtv)
        {
            uint32_t result_id = in[i + 2];
            uint32_t raw_mtv[5];
            memcpy(raw_mtv, &in[i], sizeof(raw_mtv));
            raw_mtv[2] = ray_ndc_raw;
            sb_push_n(&ob, raw_mtv, 5);
            uint32_t p00_inv[] = {
                (6u << 16) | SpvOpCompositeExtract,
                float_type,
                inv_p00,
                ray_ndc_mat,
                0,
                0
            };
            uint32_t eye_mul[] = {
                (5u << 16) | SpvOpFMul,
                float_type,
                eye_product,
                selected_offset,
                inv_p00
            };
            uint32_t eye_neg[] = {
                (4u << 16) | SpvOpFNegate,
                float_type,
                eye_shift,
                eye_product
            };
            uint32_t eye_vec[] = {
                (6u << 16) | SpvOpCompositeInsert,
                origin_vec_type,
                eye_origin,
                eye_shift,
                origin_vec,
                0
            };
            uint32_t eye_mtv[] = {
                (5u << 16) | origin_op,
                in[origin_mtv + 1],
                new_origin,
                origin_op == SpvOpMatrixTimesVector ? origin_mat : eye_origin,
                origin_op == SpvOpMatrixTimesVector ? eye_origin : origin_mat
            };
            uint32_t store_origin[] = {
                (3u << 16) | SpvOpStore,
                origin_var,
                new_origin
            };
            sb_push_n(&ob, p00_inv, 6);
            sb_push_n(&ob, eye_mul, 5);
            sb_push_n(&ob, eye_neg, 4);
            sb_push_n(&ob, eye_vec, 6);
            sb_push_n(&ob, eye_mtv, 5);
            sb_push_n(&ob, store_origin, 3);
            uint32_t x[] = {
                (5u << 16) | SpvOpCompositeExtract,
                float_type,
                ray_x,
                ray_ndc_raw,
                0
            };
            uint32_t y[] = {
                (5u << 16) | SpvOpCompositeExtract,
                float_type,
                ray_y,
                ray_ndc_raw,
                1
            };
            uint32_t z[] = {
                (5u << 16) | SpvOpCompositeExtract,
                float_type,
                ray_z,
                ray_ndc_raw,
                2
            };
            uint32_t w[] = {
                (5u << 16) | SpvOpCompositeExtract,
                float_type,
                ray_w,
                ray_ndc_raw,
                3
            };
            sb_push_n(&ob, x, 5);
            sb_push_n(&ob, y, 5);
            sb_push_n(&ob, z, 5);
            if (ray_ndc_components == 4)
                sb_push_n(&ob, w, 5);
            //Off-axis projection
            uint32_t x_conv[] = {
                (5u << 16) | SpvOpFMul,
                float_type,
                ray_conv,
                selected_offset,
                conv_const
            };
            uint32_t x_add[] = {
                (5u << 16) | SpvOpFAdd,
                float_type,
                ray_new_x,
                ray_x,
                ray_conv
            };
            sb_push_n(&ob, x_conv, 5);
            sb_push_n(&ob, x_add, 5);
            if (ray_ndc_components == 4)
            {
                uint32_t construct[] = {
                    (7u << 16) | SpvOpCompositeConstruct,
                    ray_ndc_result_type,
                    result_id,
                    ray_new_x,
                    ray_y,
                    ray_z,
                    ray_w
                };
                sb_push_n(&ob, construct, 7);
            }
            else
            {
                uint32_t construct[] = {
                    (6u << 16) | SpvOpCompositeConstruct,
                    ray_ndc_result_type,
                    result_id,
                    ray_new_x,
                    ray_y,
                    ray_z
                };
                sb_push_n(&ob, construct, 6);
            }
            STEREO_LOG(
                "RT_PATCH_STEREO result=%u raw=%u projInv=%u invP00=%u eyeProduct=%u eyeShift=%u eyeOrigin=%u newOrigin=%u selectedOffset=%u conv=%u mode=%d",
                result_id,
                ray_ndc_raw,
                ray_ndc_mat,
                inv_p00,
                eye_product,
                eye_shift,
                eye_origin,
                new_origin,
                selected_offset,
                conv_const,
                projection_mode);
            i += wc;
            continue;
        }
        if (trace_ray_fallback && op == SpvOpTraceRayKHR && wc >= 12)
        {
            uint32_t trace_origin = in[i + 7];
            uint32_t trace_launch_id = generated_id++;
            uint32_t trace_launch_z = generated_id++;
            uint32_t trace_is_left = generated_id++;
            uint32_t trace_selected_offset = generated_id++;
            uint32_t trace_origin_x_local = generated_id++;
            uint32_t trace_origin_shifted_x_local = generated_id++;
            uint32_t trace_origin_shifted_local = generated_id++;
            uint32_t trace_direction = in[i + 9];
            uint32_t trace_direction_shifted = trace_direction;
            bool camera_ray_direction = false;
            uint32_t trace_direction_value = rt_spv_trace_ray_store_value(in, in_c, i, 9);
            if (trace_direction_value && raygen_function_id)
            {
                uint32_t scan_function_id = 0;
                for (size_t j = 5; j < in_c;)
                {
                    uint32_t jop = in[j] & 0xffffu;
                    uint32_t jwc = in[j] >> 16;
                    if (!jwc || j + jwc > in_c)
                        break;
                    if (jop == SpvOpFunction)
                        scan_function_id = jwc >= 3 ? in[j + 2] : 0;
                    else if ((jop == SpvOpMatrixTimesVector || jop == SpvOpVectorTimesMatrix) &&
                        jwc >= 5 &&
                        scan_function_id == raygen_function_id &&
                        in[j + 2] == trace_direction_value)
                    {
                        camera_ray_direction = true;
                        break;
                    }
                    else if (jop == SpvOpFunctionEnd)
                        scan_function_id = 0;
                    j += jwc;
                }
            }
            uint32_t load_launch[] = {
                (4u << 16) | SpvOpLoad,
                v3uint_type,
                trace_launch_id,
                launch_id_var
            };
            uint32_t extract_launch_z[] = {
                (5u << 16) | SpvOpCompositeExtract,
                uint_type,
                trace_launch_z,
                trace_launch_id,
                2
            };
            uint32_t compare_eye[] = {
                (5u << 16) | SpvOpIEqual,
                new_bool_type,
                trace_is_left,
                trace_launch_z,
                uint_zero_const
            };
            uint32_t select_eye_offset[] = {
                (6u << 16) | SpvOpSelect,
                float_type,
                trace_selected_offset,
                trace_is_left,
                launch_z0_is_left ? left_const : right_const,
                launch_z0_is_left ? right_const : left_const
            };
            uint32_t extract_origin_x[] = {
                (5u << 16) | SpvOpCompositeExtract,
                float_type,
                trace_origin_x_local,
                trace_origin,
                0
            };
            uint32_t shift_origin_x[] = {
                (5u << 16) | SpvOpFAdd,
                float_type,
                trace_origin_shifted_x_local,
                trace_origin_x_local,
                trace_selected_offset
            };
            uint32_t insert_origin_x[] = {
                (6u << 16) | SpvOpCompositeInsert,
                v3float_type,
                trace_origin_shifted_local,
                trace_origin_shifted_x_local,
                trace_origin,
                0
            };
            sb_push_n(&ob, load_launch, 4);
            sb_push_n(&ob, extract_launch_z, 5);
            sb_push_n(&ob, compare_eye, 5);
            sb_push_n(&ob, select_eye_offset, 6);
            sb_push_n(&ob, extract_origin_x, 5);
            sb_push_n(&ob, shift_origin_x, 5);
            sb_push_n(&ob, insert_origin_x, 6);
            if (camera_ray_direction)
            {
                uint32_t trace_direction_x = generated_id++;
                uint32_t trace_direction_offset = generated_id++;
                uint32_t trace_direction_shifted_x = generated_id++;
                trace_direction_shifted = generated_id++;
                uint32_t extract_direction_x[] = {
                    (5u << 16) | SpvOpCompositeExtract,
                    float_type,
                    trace_direction_x,
                    trace_direction,
                    0
                };
                uint32_t direction_offset[] = {
                    (5u << 16) | SpvOpFMul,
                    float_type,
                    trace_direction_offset,
                    trace_selected_offset,
                    conv_const
                };
                uint32_t shift_direction_x[] = {
                    (5u << 16) | SpvOpFAdd,
                    float_type,
                    trace_direction_shifted_x,
                    trace_direction_x,
                    trace_direction_offset
                };
                uint32_t insert_direction_x[] = {
                    (6u << 16) | SpvOpCompositeInsert,
                    v3float_type,
                    trace_direction_shifted,
                    trace_direction_shifted_x,
                    trace_direction,
                    0
                };
                sb_push_n(&ob, extract_direction_x, 5);
                sb_push_n(&ob, direction_offset, 5);
                sb_push_n(&ob, shift_direction_x, 5);
                sb_push_n(&ob, insert_direction_x, 6);
            }
            sb_push_n(&ob, &in[i], 7);
            sb_push(&ob, trace_origin_shifted_local);
            sb_push(&ob, in[i + 8]);
            sb_push(&ob, trace_direction_shifted);
            sb_push_n(&ob, &in[i + 10], wc - 10);
            STEREO_LOG("RT_PATCH_TRACE_CLASSIFY i=%zu direction=%u resolved=%u camera=%u", i, trace_direction, trace_direction_value, camera_ray_direction);
            i += wc;
            continue;
        }
        if (image_patchable &&
            ((op == SpvOpImageRead && wc >= 5) ||
             (op == SpvOpImageWrite && wc >= 4)))
        {
            uint32_t image_id = op == SpvOpImageWrite ? in[i + 1] : in[i + 3];
            uint32_t coord_id = op == SpvOpImageWrite ? in[i + 2] : in[i + 4];
            uint32_t coord_operand = op == SpvOpImageWrite ? 2 : 4;
            uint32_t image_value_type = rt_spv_value_type(in, in_c, image_id);
            uint32_t coord_type = rt_spv_value_type(in, in_c, coord_id);
            uint32_t coord_scalar_type = 0;
            uint32_t coord_components = 0;
            for (size_t scan = 5; scan < in_c;)
            {
                uint32_t sw = in[scan] >> 16;
                uint32_t sop = in[scan] & 0xffffu;
                if (!sw || scan + sw > in_c)
                    break;
                if (sop == SpvOpTypeVector && sw >= 4 &&
                    in[scan + 1] == coord_type)
                {
                    coord_scalar_type = in[scan + 2];
                    coord_components = in[scan + 3];
                    break;
                }
                scan += sw;
            }
            uint32_t coord_vector3_type =
                coord_scalar_type == uint_type ? v3uint_type :
                coord_scalar_type == int_type ? v3int_type : 0;
            if (rt_spv_is_storage_image_2d(in, in_c, image_value_type) &&
                rt_spv_storage_image_has_2d_access(
                    in,
                    in_c,
                    image_value_type,
                    int_type,
                    uint_type) &&
                coord_components == 2 &&
                coord_vector3_type)
            {
                uint32_t local_launch = generated_id++;
                uint32_t local_z_u = generated_id++;
                uint32_t local_z = local_z_u;
                uint32_t local_x = generated_id++;
                uint32_t local_y = generated_id++;
                uint32_t local_coord = generated_id++;
                uint32_t load_launch[] = {
                    (4u << 16) | SpvOpLoad,
                    v3uint_type,
                    local_launch,
                    launch_id_var
                };
                uint32_t extract_z[] = {
                    (5u << 16) | SpvOpCompositeExtract,
                    uint_type,
                    local_z_u,
                    local_launch,
                    2
                };
                uint32_t extract_x[] = {
                    (5u << 16) | SpvOpCompositeExtract,
                    coord_scalar_type,
                    local_x,
                    coord_id,
                    0
                };
                uint32_t extract_y[] = {
                    (5u << 16) | SpvOpCompositeExtract,
                    coord_scalar_type,
                    local_y,
                    coord_id,
                    1
                };
                if (coord_scalar_type == int_type)
                {
                    local_z = generated_id++;
                    uint32_t cast_z[] = {
                        (4u << 16) | SpvOpBitcast,
                        int_type,
                        local_z,
                        local_z_u
                    };
                    sb_push_n(&ob, load_launch, 4);
                    sb_push_n(&ob, extract_z, 5);
                    sb_push_n(&ob, cast_z, 4);
                }
                else
                {
                    sb_push_n(&ob, load_launch, 4);
                    sb_push_n(&ob, extract_z, 5);
                }
                uint32_t construct_coord[] = {
                    (6u << 16) | SpvOpCompositeConstruct,
                    coord_vector3_type,
                    local_coord,
                    local_x,
                    local_y,
                    local_z
                };
                sb_push_n(&ob, extract_x, 5);
                sb_push_n(&ob, extract_y, 5);
                sb_push_n(&ob, construct_coord, 6);
                sb_push_n(&ob, &in[i], wc);
                ob.w[ob.n - wc + coord_operand] = local_coord;
                i += wc;
                continue;
            }
        }
        sb_push_n(&ob, &in[i], wc);
        i += wc;
    }
    ob.w[3] = generated_id;
    *out = ob.w;
    *out_c = ob.n;
    STEREO_LOG(
        "RT_PATCH_SUCCESS image_type=%u texel_type=%u read_coord=%u write_coord=%u launch=%u origin_vec=%u ray_ndc_vec=%u projection_mode=%d lo=%+.9f ro=%+.9f conv=%+.9f mode=launch_z_eye_camera",
        image_type,
        image_texel_type,
        image_read_coord,
        image_write_coord,
        launch_id_load,
        origin_vec,
        ray_ndc_vec,
        projection_mode,
        lo,
        ro,
        conv);
    if (trace_ray_fallback) STEREO_LOG("RT_PATCH_TRACE_ORIGIN_FALLBACK rays=%u axis=world_x", trace_ray_count);
    return true;
}

/* ── Helpers ─────────────────────────────────────────────────────────────── */
static bool is_patchable_spv(const uint32_t *w, size_t c)
{
    if (c<5||w[0]!=SPIRV_MAGIC) return false;
    for (size_t i=5;i<c;) {
        uint32_t op=w[i]&0xffff, wc=w[i]>>16; if (!wc||i+wc>c) break;
        if (op==SpvOpEntryPoint&&wc>=2) {
            uint32_t e=w[i+1];
            return e==SpvExecVertex||e==SpvExecGeometry||e==SpvExecTessEval||e==SpvExecFragment;
        }
        i+=wc;
    }
    return false;
}

static void log_rt_raygen_spv(const uint32_t *w, size_t c)
{
    if (!w || c < 5 || w[0] != SPIRV_MAGIC)
        return;
    for (size_t i = 5; i < c;)
    {
        uint32_t op = w[i] & 0xffffu;
        uint32_t wc = w[i] >> 16;
        if (!wc || i + wc > c)
            break;
        if (op == SpvOpEntryPoint && wc >= 3)
        {
            STEREO_LOG(
                "RT_SPV_ENTRYPOINT model=%u function=%u words=%u",
                w[i + 1],
                w[i + 2],
                wc);
        }
        else if (op == SpvOpDecorate && wc >= 4)
        {
            STEREO_LOG(
                "RT_SPV_DECORATE target=%u decoration=%u value=%u",
                w[i + 1],
                w[i + 2],
                w[i + 3]);
        }
        else if (op == SpvOpTypeImage && wc >= 9)
        {
            STEREO_LOG(
                "RT_SPV_TYPE_IMAGE id=%u sampled_type=%u dim=%u depth=%u arrayed=%u ms=%u sampled=%u format=%u",
                w[i + 1],
                w[i + 2],
                w[i + 3],
                w[i + 4],
                w[i + 5],
                w[i + 6],
                w[i + 7],
                w[i + 8]);
        }
        else if (op == SpvOpVariable && wc >= 4)
        {
            STEREO_LOG(
                "RT_SPV_VARIABLE result_type=%u id=%u storage=%u",
                w[i + 1],
                w[i + 2],
                w[i + 3]);
        }
        else if (op == SpvOpImageWrite && wc >= 4)
        {
            STEREO_LOG(
                "RT_SPV_IMAGE_WRITE image=%u coord=%u value=%u",
                w[i + 1],
                w[i + 2],
                w[i + 3]);
        }
        else if (op == SpvOpLoad && wc >= 4)
        {
            STEREO_LOG(
                "RT_SPV_LOAD result_type=%u result=%u pointer=%u",
                w[i + 1],
                w[i + 2],
                w[i + 3]);
        }
        i += wc;
    }
}

static bool is_rt_raygen_spv(const uint32_t *w, size_t c)
{
    if (c < 5 || w[0] != SPIRV_MAGIC)
        return false;
    for (size_t i = 5; i < c;)
    {
        uint32_t op = w[i] & 0xffffu;
        uint32_t wc = w[i] >> 16;
        if (!wc || i + wc > c)
            break;
        if (op == SpvOpEntryPoint && wc >= 2)
            return w[i + 1] == SpvExecutionModelRayGenerationKHR;
        i += wc;
    }
    return false;
}

static StereoShaderCache *
cache_find(StereoDevice *sd, VkShaderModule mod)
{
    if (!sd)
        return NULL;
    for (uint32_t i = 0; i < sd->shader_cache_count; i++)
    {
        StereoShaderCache *e = &sd->shader_cache[i];
        if (e->handle == mod)
        {
            STEREO_LOG(
                "CACHE_FIND_HIT module=%p hash=%016llx words=%zu",
                (void *)mod,
                (unsigned long long)hash_spv(e->spv, e->words),
                e->words);
            return e;
        }
    }
    STEREO_LOG(
        "CACHE_FIND_MISS module=%p",
        (void *)mod);
    return NULL;
}

static void cache_add(StereoDevice *sd, VkShaderModule h,
                      const uint32_t *spv, size_t words) {
    if (sd->shader_cache_count>=MAX_SHADER_CACHE) return;
    uint32_t *cp=malloc(words*4); if (!cp) return;
    memcpy(cp,spv,words*4);
    CHECK_ARRAY_COUNT(sd->shader_cache_count, MAX_SHADER_CACHE, "shader_cache_count");
    StereoShaderCache *e=&sd->shader_cache[sd->shader_cache_count++];
    e->handle=h; e->spv=cp; e->words=words; e->exec_model=-1;
    for (size_t i=5;i<words;) {
        uint32_t wc=spv[i]>>16;
        uint32_t op=spv[i]&0xffff;
        if (!wc || i+wc>words) break;
        if (op==SpvOpEntryPoint && wc>=3) {
            e->exec_model=(int)spv[i+1];
            STEREO_LOG(
                "SHADER_CACHE_ENTRYPOINT module=%p exec_model=%d function=%u",
                (void*)h,
                e->exec_model,
                spv[i+2]);
            break;
        }
        i+=wc;
    }
    STEREO_LOG(
        "SHADER_CACHE_ADD module=%p hash=%016llx words=%zu exec_model=%d",
        (void*)h,
        (unsigned long long)hash_spv(spv,words),
        words,
        e->exec_model);
}
static void cache_remove(StereoDevice *sd, VkShaderModule h)
{
    for (uint32_t i = 0; i < sd->shader_cache_count; i++)
    {
        if (sd->shader_cache[i].handle == h)
        {
            free(sd->shader_cache[i].spv);
            uint32_t last = --sd->shader_cache_count;
            if (i != last)
                sd->shader_cache[i] = sd->shader_cache[last];
            memset(&sd->shader_cache[last], 0,
                   sizeof(sd->shader_cache[last]));
            return;
        }
    }
}

/* ── vkCreateShaderModule ─────────────────────────────────────────────────── */
VKAPI_ATTR VkResult VKAPI_CALL
stereo_CreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo *pCI,
                          const VkAllocationCallbacks *pAlloc, VkShaderModule *pSM)
{
    STEREO_LOG("CALLED stereo_CreateShaderModule");
    StereoDevice *sd=stereo_device_from_handle(device);
    if (!sd) return VK_ERROR_DEVICE_LOST;
    STEREO_LOG("CALL real CreateShaderModule");
    VkResult res=sd->real.CreateShaderModule(sd->real_device,pCI,pAlloc,pSM);
    STEREO_LOG("RETURN real CreateShaderModule result=%d", res);
    if (res!=VK_SUCCESS) return res;
    if (!sd->stereo.enabled) return VK_SUCCESS;
    const uint32_t *spv = (const uint32_t *)pCI->pCode;
    size_t wc = pCI->codeSize / 4;
    uint64_t h = hash_spv(spv, wc);
    STEREO_LOG(
        "CREATE_SHADER module=%p hash=%016llx words=%zu patchable=%u",
        (void *)*pSM,
        (unsigned long long)h,
        wc,
        is_patchable_spv(spv, wc));
    STEREO_LOG(
        "SHADER_MODULE words=%u hash=%016llx",
        wc,
        (unsigned long long)h);
    const char *dump = stereo_getenv("VKS3D_DUMP_SPIRV");
    if (dump)
    {
        char dp[512];
        _snprintf(
            dp,
            sizeof(dp) - 1,
            "%s\\%016llx-_s.spv",
            dump,
            (unsigned long long)h);
        FILE *f = fopen(dp, "rb");
        if (!f)
        {
            f = fopen(dp, "wb");
            if (f)
            {
                fwrite(
                    spv,
                    4,
                    wc,
                    f);
                fclose(f);
            }
        }
        else
        {
            fclose(f);
        }
    }
    int create_exec_model=-1;
    for (size_t i=5;i<wc;) {
        uint32_t iw=spv[i]>>16;
        uint32_t io=spv[i]&0xffff;
        if (!iw || i+iw>wc) break;
        if (io==SpvOpEntryPoint && iw>=3) {
            create_exec_model=(int)spv[i+1];
            STEREO_LOG(
                "CREATE_SHADER_ENTRY module=%p exec_model=%d function=%u",
                (void*)*pSM,
                create_exec_model,
                spv[i+2]);
            break;
        }
        i+=iw;
    }
    bool create_is_mesh =
    create_exec_model == SpvExecMeshEXT;
    bool create_is_patchable =
    is_patchable_spv(spv,wc);
    bool create_is_rt_raygen =
    is_rt_raygen_spv(spv,wc);
    STEREO_LOG(
        "CREATE_SHADER_CLASS module=%p exec_model=%d patchable=%u mesh=%u rt_raygen=%u",
        (void*)*pSM,
        create_exec_model,
        (unsigned)create_is_patchable,
        (unsigned)create_is_mesh,
        (unsigned)create_is_rt_raygen);
    if (create_is_rt_raygen)
        log_rt_raygen_spv(spv, wc);
    if (create_is_patchable || create_is_mesh || create_is_rt_raygen)
    {
        cache_add(sd,*pSM,spv,wc);
    }
    STEREO_LOG(
        "CREATE_SHADER_DONE module=%p hash=%016llx",
        (void *)*pSM,
        (unsigned long long)h);
    return VK_SUCCESS;
}

static const VkShaderModuleCreateInfo *stereo_stage_inline_spv(const VkPipelineShaderStageCreateInfo *stage)
{
    const VkBaseInStructure *x=(const VkBaseInStructure *)stage->pNext;
    while(x)
    {
        if(x->sType==VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO)
            return (const VkShaderModuleCreateInfo *)x;
        x=x->pNext;
    }
    return NULL;
}

/* Semantic VSM fragment signatures:
 * bit 0: output moments (z, z*z) from FragCoord.z
 * bit 1: multi-tap, offset moment filtering into a vec2 output
 */
static uint32_t
stereo_classify_vsm_fs(const uint32_t *w, size_t words)
{
    if (!w || words < 5 || w[0] != SPIRV_MAGIC || !w[3] || w[3] > 1048576)
        return 0;
    uint32_t bound = w[3];
    uint8_t *fragcoord = calloc(bound, 1);
    uint8_t *frag_z_ptr = calloc(bound, 1);
    uint8_t *frag_z_value = calloc(bound, 1);
    uint8_t *float_type = calloc(bound, 1);
    uint8_t *vec2_type = calloc(bound, 1);
    uint8_t *output_vec2 = calloc(bound, 1);
    uint32_t *pointer_pointee = calloc(bound, sizeof(uint32_t));
    uint32_t *pointer_storage = calloc(bound, sizeof(uint32_t));
    uint32_t *constant_value = calloc(bound, sizeof(uint32_t));
    uint8_t *constant_known = calloc(bound, 1);
    if (!fragcoord || !frag_z_ptr || !frag_z_value || !float_type || !vec2_type || !output_vec2 || !pointer_pointee || !pointer_storage || !constant_value || !constant_known)
    {
        free(fragcoord); free(frag_z_ptr); free(frag_z_value); free(float_type); free(vec2_type); free(output_vec2); free(pointer_pointee); free(pointer_storage); free(constant_value); free(constant_known);
        return 0;
    }
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffff;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpDecorate && wc >= 4 && w[i + 2] == SpvDecorationBuiltIn && w[i + 3] == SpvBuiltInFragCoord && w[i + 1] < bound)
            fragcoord[w[i + 1]] = 1;
        else if (op == SpvOpTypeFloat && wc >= 3 && w[i + 1] < bound)
            float_type[w[i + 1]] = 1;
        else if (op == SpvOpTypeVector && wc >= 4 && w[i + 1] < bound && w[i + 3] >= 2 && w[i + 3] <= 4 && w[i + 2] < bound && float_type[w[i + 2]])
            vec2_type[w[i + 1]] = 1;
        else if (op == SpvOpTypePointer && wc >= 4 && w[i + 1] < bound)
        {
            pointer_storage[w[i + 1]] = w[i + 2];
            pointer_pointee[w[i + 1]] = w[i + 3];
        }
        else if (op == SpvOpConstant && wc >= 4 && w[i + 2] < bound)
        {
            constant_value[w[i + 2]] = w[i + 3];
            constant_known[w[i + 2]] = 1;
        }
        else if (op == SpvOpVariable && wc >= 4 && w[i + 2] < bound && w[i + 1] < bound)
        {
            if (w[i + 3] == SpvStorageClassInput && fragcoord[w[i + 2]])
                fragcoord[w[i + 2]] = 2;
            if (w[i + 3] == SpvStorageClassOutput && pointer_storage[w[i + 1]] == SpvStorageClassOutput && pointer_pointee[w[i + 1]] < bound && vec2_type[pointer_pointee[w[i + 1]]])
                output_vec2[w[i + 2]] = 1;
        }
        i += wc;
    }
    uint32_t frag_z_loads = 0;
    uint32_t moment_squares = 0;
    uint32_t stores = 0;
    uint32_t samples = 0;
    uint32_t offset_samples = 0;
    uint32_t extracts = 0;
    uint32_t adds = 0;
    uint32_t multiplies = 0;
    uint32_t output_vec2_count = 0;
    for (uint32_t id = 1; id < bound; ++id)
        output_vec2_count += output_vec2[id] != 0;
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffff;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpAccessChain && wc >= 5 && w[i + 2] < bound && w[i + 3] < bound)
        {
            uint32_t last = w[i + wc - 1];
            if (fragcoord[w[i + 3]] == 2 && last < bound && constant_known[last] && constant_value[last] == 2)
                frag_z_ptr[w[i + 2]] = 1;
        }
        else if (op == SpvOpLoad && wc >= 4 && w[i + 2] < bound && w[i + 3] < bound && frag_z_ptr[w[i + 3]])
        {
            frag_z_value[w[i + 2]] = 1;
            frag_z_loads++;
        }
        else if (op == SpvOpFMul && wc >= 5 && w[i + 3] == w[i + 4] && w[i + 3] < bound && frag_z_value[w[i + 3]])
            moment_squares++;
        else if (op == SpvOpStore && wc >= 3)
            stores++;
        else if ((op == SpvOpImageSampleImplicitLod || op == SpvOpImageSampleExplicitLod) && wc >= 6)
        {
            samples++;
            if (w[i + 5] & 8)
                offset_samples++;
        }
        else if (op == SpvOpCompositeExtract && wc >= 4)
            extracts++;
        else if (op == SpvOpFAdd && wc >= 5)
            adds++;
        else if (op == SpvOpFMul && wc >= 5)
            multiplies++;
        i += wc;
    }
    uint32_t result = 0;
    if (frag_z_loads && moment_squares && output_vec2_count && stores >= 2)
        result |= 1;
    if (output_vec2_count && samples >= 2 && offset_samples >= 2 && extracts >= 4 && adds >= 2 && multiplies >= 2)
        result |= 2;
    STEREO_LOG("VSM_FS_CLASSIFY role=0x%x words=%zu frag_z=%u squares=%u outputs2=%u samples=%u offset_samples=%u extracts=%u adds=%u multiplies=%u stores=%u",
        result,words,frag_z_loads,moment_squares,output_vec2_count,samples,offset_samples,extracts,adds,multiplies,stores);
    free(fragcoord); free(frag_z_ptr); free(frag_z_value); free(float_type); free(vec2_type); free(output_vec2); free(pointer_pointee); free(pointer_storage); free(constant_value); free(constant_known);
    return result;
}

static bool
stereo_fs_uses_fragcoord_sample(const uint32_t *w, size_t words)
{
    if (!w || words < 5 || w[0] != SPIRV_MAGIC || !w[3] || w[3] > 1048576)
        return false;
    uint32_t bound = w[3];
    uint8_t *fragcoord = calloc(bound, 1);
    uint8_t *input_var = calloc(bound, 1);
    if (!fragcoord || !input_var)
    {
        free(fragcoord);
        free(input_var);
        return false;
    }
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffff;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpDecorate && wc >= 4 &&
            w[i + 1] < bound &&
            w[i + 2] == SpvDecorationBuiltIn &&
            w[i + 3] == SpvBuiltInFragCoord)
            fragcoord[w[i + 1]] = 1;
        else if (op == SpvOpVariable && wc >= 4 &&
            w[i + 2] < bound &&
            w[i + 3] == SpvStorageClassInput)
            input_var[w[i + 2]] = 1;
        i += wc;
    }
    bool reads_fragcoord = false;
    bool samples_image = false;
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffff;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpLoad && wc >= 4 &&
            w[i + 3] < bound &&
            fragcoord[w[i + 3]] &&
            input_var[w[i + 3]])
            reads_fragcoord = true;
        switch (op)
        {
        case SpvOpImageSampleImplicitLod:
        case SpvOpImageSampleExplicitLod:
        case SpvOpImageSampleDrefImplicitLod:
        case SpvOpImageSampleDrefExplicitLod:
        case SpvOpImageSampleProjImplicitLod:
        case SpvOpImageSampleProjExplicitLod:
        case SpvOpImageSampleProjDrefImplicitLod:
        case SpvOpImageSampleProjDrefExplicitLod:
            samples_image = true;
            break;
        default:
            break;
        }
        i += wc;
    }
    free(fragcoord);
    free(input_var);
    return reads_fragcoord && samples_image;
}

static bool
stereo_fs_uses_dref_sample(const uint32_t *w, size_t words)
{
    if (!w || words < 5 || w[0] != SPIRV_MAGIC)
        return false;
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffff;
        if (!wc || i + wc > words)
            break;
        switch (op)
        {
        case SpvOpImageSampleDrefImplicitLod:
        case SpvOpImageSampleDrefExplicitLod:
        case SpvOpImageSampleProjDrefImplicitLod:
        case SpvOpImageSampleProjDrefExplicitLod:
        case SpvOpImageDrefGather:
            return true;
        default:
            break;
        }
        i += wc;
    }
    return false;
}

static bool
stereo_fs_uses_image_sample(const uint32_t *w, size_t words)
{
    if (!w || words < 5 || w[0] != SPIRV_MAGIC)
        return false;
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffff;
        if (!wc || i + wc > words)
            break;
        switch (op)
        {
        case SpvOpImageSampleImplicitLod:
        case SpvOpImageSampleExplicitLod:
        case SpvOpImageSampleDrefImplicitLod:
        case SpvOpImageSampleDrefExplicitLod:
        case SpvOpImageSampleProjImplicitLod:
        case SpvOpImageSampleProjExplicitLod:
        case SpvOpImageSampleProjDrefImplicitLod:
        case SpvOpImageSampleProjDrefExplicitLod:
            return true;
        default:
            break;
        }
        i += wc;
    }
    return false;
}

static bool
stereo_fs_uses_v2_input_sample_coord(const uint32_t *w, size_t words)
{
    if (!w || words < 5 || w[0] != SPIRV_MAGIC || !w[3] || w[3] > 1048576)
        return false;
    uint32_t bound = w[3];
    uint8_t *vec2_type = calloc(bound, 1);
    uint8_t *input_var = calloc(bound, 1);
    uint8_t *coord_v2_input = calloc(bound, 1);
    uint32_t *ptr_root = calloc(bound, sizeof(uint32_t));
    if (!vec2_type || !input_var || !coord_v2_input || !ptr_root)
    {
        free(vec2_type);
        free(input_var);
        free(coord_v2_input);
        free(ptr_root);
        return false;
    }
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffff;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpTypeVector && wc >= 4 && w[i + 1] < bound && w[i + 3] == 2)
            vec2_type[w[i + 1]] = 1;
        else if (op == SpvOpVariable && wc >= 4 && w[i + 2] < bound)
        {
            ptr_root[w[i + 2]] = w[i + 2];
            input_var[w[i + 2]] = (w[i + 3] == SpvStorageClassInput);
        }
        i += wc;
    }
    bool result = false;
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffff;
        if (!wc || i + wc > words)
            break;
        switch (op)
        {
        case SpvOpImageSampleImplicitLod:
        case SpvOpImageSampleExplicitLod:
        case SpvOpImageSampleDrefImplicitLod:
        case SpvOpImageSampleDrefExplicitLod:
        case SpvOpImageSampleProjImplicitLod:
        case SpvOpImageSampleProjExplicitLod:
        case SpvOpImageSampleProjDrefImplicitLod:
        case SpvOpImageSampleProjDrefExplicitLod:
            if (wc >= 5 && w[i + 4] < bound && coord_v2_input[w[i + 4]])
            {
                result = true;
                break;
            }
            break;
        default:
            break;
        }
        if (result)
            break;
        if ((op == SpvOpAccessChain || op == SpvOpInBoundsAccessChain || op == SpvOpPtrAccessChain) && wc >= 4 && w[i + 2] < bound && w[i + 3] < bound)
            ptr_root[w[i + 2]] = ptr_root[w[i + 3]];
        else if (op == SpvOpCopyObject && wc >= 4 && w[i + 2] < bound && w[i + 3] < bound)
            ptr_root[w[i + 2]] = ptr_root[w[i + 3]];
        if (op == SpvOpLoad && wc >= 4 && w[i + 1] < bound && w[i + 2] < bound && w[i + 3] < bound)
        {
            uint32_t root = ptr_root[w[i + 3]];
            if (vec2_type[w[i + 1]] && root < bound && input_var[root])
                coord_v2_input[w[i + 2]] = 1;
        }
        else if (wc >= 4 && w[i + 1] < bound && w[i + 2] < bound && vec2_type[w[i + 1]])
        {
            size_t first = 0;
            size_t last = 0;
            switch (op)
            {
            case SpvOpCopyObject:
            case SpvOpFNegate:
            case SpvOpCompositeExtract:
            case SpvOpBitcast:
            case SpvOpFConvert:
                if (wc >= 4) { first = i + 3; last = i + 4; }
                break;
            case SpvOpVectorShuffle:
                if (wc >= 5) { first = i + 3; last = i + 5; }
                break;
            case SpvOpCompositeConstruct:
                if (wc >= 4) { first = i + 3; last = i + wc; }
                break;
            case SpvOpCompositeInsert:
                if (wc >= 5) { first = i + 3; last = i + 5; }
                break;
            case SpvOpSelect:
                if (wc >= 6) { first = i + 4; last = i + 6; }
                break;
            case SpvOpPhi:
                if (wc >= 5)
                {
                    for (size_t k = i + 3; k < i + wc; k += 2)
                        if (w[k] < bound && coord_v2_input[w[k]])
                            coord_v2_input[w[i + 2]] = 1;
                }
                break;
            case SpvOpFAdd:
            case SpvOpFSub:
            case SpvOpFMul:
            case SpvOpFDiv:
            case SpvOpVectorTimesScalar:
            case SpvOpVectorTimesMatrix:
                if (wc >= 5) { first = i + 3; last = i + wc; }
                break;
            case SpvOpExtInst:
                if (wc >= 5) { first = i + 5; last = i + wc; }
                break;
            default:
                break;
            }
            for (size_t k = first; k < last; ++k)
                if (w[k] < bound && coord_v2_input[w[k]])
                    coord_v2_input[w[i + 2]] = 1;
        }
        i += wc;
    }
    free(vec2_type);
    free(input_var);
    free(coord_v2_input);
    free(ptr_root);
    return result;
}

static bool
stereo_fs_shadow_receiver_signature(const uint32_t *w,size_t words)
{
    if(!w||words<5||w[0]!=SPIRV_MAGIC||!w[3]||w[3]>1048576)
        return false;
    uint32_t bound=w[3];
    uint32_t *sets=malloc(bound*sizeof(uint32_t));
    uint32_t *bindings=malloc(bound*sizeof(uint32_t));
    uint32_t *locations=malloc(bound*sizeof(uint32_t));
    uint32_t *storage=malloc(bound*sizeof(uint32_t));
    if(!sets||!bindings||!locations||!storage)
    {
        free(sets);free(bindings);free(locations);free(storage);
        return false;
    }
    for(uint32_t id=0;id<bound;id++)
    {
        sets[id]=bindings[id]=locations[id]=storage[id]=~0u;
    }
    for(size_t i=5;i<words;)
    {
        uint32_t wc=w[i]>>16;
        uint32_t op=w[i]&0xffff;
        if(!wc||i+wc>words)
            break;
        if(op==SpvOpDecorate&&wc>=4&&w[i+1]<bound)
        {
            uint32_t id=w[i+1];
            if(w[i+2]==SpvDecorationDescriptorSet)sets[id]=w[i+3];
            if(w[i+2]==SpvDecorationBinding)bindings[id]=w[i+3];
            if(w[i+2]==SpvDecorationLocation)locations[id]=w[i+3];
        }
        else if(op==SpvOpVariable&&wc>=4&&w[i+2]<bound)
            storage[w[i+2]]=w[i+3];
        i+=wc;
    }
    bool input_projected=false;
    bool input_surface=false;
    bool output_color=false;
    bool shadow_image=false;
    bool object_data=false;
    for(uint32_t id=0;id<bound;id++)
    {
        if(storage[id]==SpvStorageClassInput&&locations[id]==1)input_projected=true;
        if(storage[id]==SpvStorageClassInput&&locations[id]==2)input_surface=true;
        if(storage[id]==SpvStorageClassOutput&&locations[id]==0)output_color=true;
        if(storage[id]==SpvStorageClassUniformConstant&&sets[id]==1&&bindings[id]==0)shadow_image=true;
        if(storage[id]==SpvStorageClassStorageBuffer&&sets[id]==2&&bindings[id]==0)object_data=true;
    }
    bool result=input_projected&&input_surface&&output_color&&shadow_image&&object_data&&stereo_fs_uses_image_sample(w,words);
    free(sets);free(bindings);free(locations);free(storage);
    return result;
}

static bool
stereo_fs_uses_arrayed_image_sample(const uint32_t *w, size_t words)
{
    if (!w || words < 5 || w[0] != SPIRV_MAGIC || !w[3] || w[3] > 1048576)
        return false;
    uint32_t bound = w[3];
    uint32_t *load_type = calloc(bound, sizeof(uint32_t));
    uint32_t *sampled_image = calloc(bound, sizeof(uint32_t));
    uint8_t *arrayed_type = calloc(bound, 1);
    if (!load_type || !sampled_image || !arrayed_type)
    {
        free(load_type);
        free(sampled_image);
        free(arrayed_type);
        return false;
    }
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffff;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpTypeImage && wc >= 9 && w[i + 1] < bound && w[i + 5] == 1)
            arrayed_type[w[i + 1]] = 1;
        else if (op == SpvOpLoad && wc >= 4 && w[i + 1] < bound && w[i + 2] < bound)
            load_type[w[i + 2]] = w[i + 1];
        else if (op == SpvOpSampledImage && wc >= 5 && w[i + 2] < bound)
            sampled_image[w[i + 2]] = w[i + 3];
        i += wc;
    }
    bool result = false;
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffff;
        if (!wc || i + wc > words)
            break;
        bool sampled = false;
        bool direct_image = false;
        switch (op)
        {
        case SpvOpImageSampleImplicitLod:
        case SpvOpImageSampleExplicitLod:
        case SpvOpImageSampleDrefImplicitLod:
        case SpvOpImageSampleDrefExplicitLod:
        case SpvOpImageSampleProjImplicitLod:
        case SpvOpImageSampleProjExplicitLod:
        case SpvOpImageSampleProjDrefImplicitLod:
        case SpvOpImageSampleProjDrefExplicitLod:
        case SpvOpImageGather:
        case SpvOpImageDrefGather:
            sampled = true;
            break;
        case SpvOpImageFetch:
        case SpvOpImageRead:
            direct_image = true;
            break;
        default:
            break;
        }
        if (sampled && wc >= 4 && w[i + 3] < bound)
        {
            uint32_t image = sampled_image[w[i + 3]];
            if (image < bound && load_type[image] < bound && arrayed_type[load_type[image]])
                result = true;
        }
        else if (direct_image && wc >= 4 && w[i + 3] < bound)
        {
            uint32_t type = load_type[w[i + 3]];
            if (type < bound && arrayed_type[type])
                result = true;
        }
        if (result)
            break;
        i += wc;
    }
    free(load_type);
    free(sampled_image);
    free(arrayed_type);
    return result;
}

static bool
stereo_vs_uses_transformed_position(const uint32_t *w, size_t words)
{
    if (!w || words < 5 || w[0] != SPIRV_MAGIC || !w[3] || w[3] > 1048576)
        return false;
    uint32_t bound = w[3];
    uint32_t *ptr_base = calloc(bound, sizeof(uint32_t));
    uint8_t *storage = calloc(bound, 1);
    uint8_t *position = calloc(bound, 1);
    uint8_t *taint = calloc(bound, 1);
    uint8_t *derived = calloc(bound, 1);
    if (!ptr_base || !storage || !position || !taint || !derived)
    {
        free(ptr_base);
        free(storage);
        free(position);
        free(taint);
        free(derived);
        return false;
    }
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffff;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpVariable && wc >= 4 && w[i + 2] < bound)
        {
            storage[w[i + 2]] = w[i + 3];
            ptr_base[w[i + 2]] = w[i + 2];
        }
        else if (op == SpvOpDecorate && wc >= 4 && w[i + 1] < bound && w[i + 2] == SpvDecorationBuiltIn && w[i + 3] == SpvBuiltInPosition)
            position[w[i + 1]] = 1;
        else if ((op == SpvOpAccessChain || op == SpvOpInBoundsAccessChain || op == SpvOpPtrAccessChain) && wc >= 4 && w[i + 2] < bound && w[i + 3] < bound)
            ptr_base[w[i + 2]] = ptr_base[w[i + 3]] ? ptr_base[w[i + 3]] : w[i + 3];
        i += wc;
    }
    uint32_t pos_uniform = 0;
    uint32_t pos_input = 0;
    uint32_t pos_const = 0;
    for (size_t i = 5; i < words;)
    {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xffff;
        if (!wc || i + wc > words)
            break;
        if (op == SpvOpLoad && wc >= 4 && w[i + 2] < bound && w[i + 3] < bound)
        {
            uint32_t root = ptr_base[w[i + 3]];
            if (root < bound)
            {
                if (storage[root] == SpvStorageClassInput)
                    taint[w[i + 2]] |= 1;
                else if (storage[root] == SpvStorageClassUniform || storage[root] == SpvStorageClassPushConstant || storage[root] == SpvStorageClassStorageBuffer)
                    taint[w[i + 2]] |= 2;
            }
        }
        else if (op == SpvOpStore && wc >= 3 && w[i + 1] < bound && w[i + 2] < bound)
        {
            uint32_t root = ptr_base[w[i + 1]];
            uint32_t value = w[i + 2];
            if (root < bound && position[root])
            {
                uint32_t count = w[i + 1] == root ? 4 : 1;
                if ((taint[value] & 3) == 3 && derived[value])
                    pos_uniform += count;
                else if ((taint[value] & 1) && derived[value])
                    pos_input += count;
                else if (!taint[value])
                    pos_const += count;
            }
        }
        else
        {
            uint32_t result_id = 0;
            size_t start = 0;
            size_t end = 0;
            bool derived_op = false;
            switch (op)
            {
            case SpvOpFunctionCall:
                if (wc >= 4)
                {
                    result_id = w[i + 2];
                    start = i + 4;
                    end = i + wc;
                    derived_op = true;
                }
                break;
            case SpvOpExtInst:
                if (wc >= 5)
                {
                    result_id = w[i + 2];
                    start = i + 5;
                    end = i + wc;
                    derived_op = true;
                }
                break;
            case SpvOpCompositeConstruct:
                if (wc >= 3)
                {
                    result_id = w[i + 2];
                    start = i + 3;
                    end = i + wc;
                }
                break;
            case SpvOpCompositeExtract:
                if (wc >= 4)
                {
                    result_id = w[i + 2];
                    start = i + 3;
                    end = i + 4;
                }
                break;
            case SpvOpVectorShuffle:
                if (wc >= 5)
                {
                    result_id = w[i + 2];
                    start = i + 3;
                    end = i + 5;
                }
                break;
            case SpvOpCopyObject:
                if (wc >= 4)
                {
                    result_id = w[i + 2];
                    start = i + 3;
                    end = i + 4;
                }
                break;
            case SpvOpSelect:
                if (wc >= 6)
                {
                    result_id = w[i + 2];
                    start = i + 3;
                    end = i + 6;
                }
                break;
            case SpvOpPhi:
                if (wc >= 5 && w[i + 2] < bound)
                {
                    result_id = w[i + 2];
                    for (size_t j = i + 3; j < i + wc; j += 2)
                        if (w[j] < bound)
                        {
                            taint[result_id] |= taint[w[j]];
                            derived[result_id] |= derived[w[j]];
                        }
                    }
                    break;
                case SpvOpFAdd:
                case SpvOpFSub:
                case SpvOpFMul:
                case SpvOpFDiv:
                case SpvOpFNegate:
                case SpvOpDot:
                case SpvOpVectorTimesMatrix:
                case SpvOpMatrixTimesVector:
                case SpvOpVectorTimesScalar:
                case SpvOpMatrixTimesScalar:
                case SpvOpIAdd:
                case SpvOpISub:
                case SpvOpIMul:
                    if (wc >= 4)
                    {
                        result_id = w[i + 2];
                        start = i + 3;
                        end = i + wc;
                        derived_op = true;
                    }
                    break;
                default:
                    break;
                }
                if (result_id && result_id < bound && end > start)
                {
                    for (size_t j = start; j < end; j++)
                        if (w[j] < bound)
                        {
                            taint[result_id] |= taint[w[j]];
                            derived[result_id] |= derived[w[j]];
                        }
                        if (derived_op)
                            derived[result_id] = 1;
                    }
                }
                i += wc;
            }
            bool result = pos_uniform >= 3 || (pos_input >= 2 && pos_const >= 2);
            free(ptr_base);
            free(storage);
            free(position);
            free(taint);
            free(derived);
            return result;
        }

/* Stage SPIR-V: cached shader module if known, else the inline
 * VkShaderModuleCreateInfo chained into the stage (DXVK GPL / module-less stages).
 * tmp is caller storage; the returned pointer is valid for the caller's scope. */
static StereoShaderCache *
stereo_stage_spv(StereoDevice *sd, const VkPipelineShaderStageCreateInfo *st,
    StereoShaderCache *tmp)
{
    StereoShaderCache *e = cache_find(sd, st->module);
    if (e)
        return e;
    const VkShaderModuleCreateInfo *smci = stereo_stage_inline_spv(st);
    if (smci && smci->pCode && smci->codeSize >= 20 && (smci->codeSize & 3) == 0)
    {
        memset(tmp, 0, sizeof(*tmp));
        tmp->spv        = (uint32_t *)smci->pCode;
        tmp->words      = smci->codeSize / 4;
        tmp->exec_model = -1;
        return tmp;
    }
    return NULL;
}

/* ── vkCreateGraphicsPipelines ───────────────────────────────────────────── */
VKAPI_ATTR VkResult VKAPI_CALL
stereo_CreateGraphicsPipelines(VkDevice device, VkPipelineCache pc,
    uint32_t N, const VkGraphicsPipelineCreateInfo *pCI,
    const VkAllocationCallbacks *pAlloc, VkPipeline *pP)
{
    STEREO_LOG(
        "CALLED stereo_CreateGraphicsPipelines this=%p",
        (void*)&stereo_CreateGraphicsPipelines);
    StereoDevice *sd=stereo_device_from_handle(device);
    if (!sd) return VK_ERROR_DEVICE_LOST;
    STEREO_LOG("PIPE_IN_RAW N=%u pCI=%p first=%p renderPass=%p stageCount=%u pNext=%p",
               N,
               (void*)pCI,
               (N > 0 ? (void*)&pCI[0] : NULL),
               (N > 0 ? (void*)pCI[0].renderPass : NULL),
               (N > 0 ? pCI[0].stageCount : 0),
               (N > 0 ? pCI[0].pNext : NULL));
    STEREO_LOG(
        "PIPE_CREATE_BEGIN N=%u multiview=%d enabled=%d",
        N,
        sd->stereo.multiview,
        sd->stereo.enabled);
    if (!sd->stereo.enabled)
        return sd->real.CreateGraphicsPipelines(sd->real_device,pc,N,pCI,pAlloc,pP);
    VkShaderModule                   *tmp_mod = calloc(N, sizeof(VkShaderModule));
    VkShaderModule                   *tmp_fs_mod = calloc(N, sizeof(VkShaderModule));
    VkPipelineShaderStageCreateInfo **tst     = calloc(N, sizeof(void*));
    VkGraphicsPipelineCreateInfo     *infos   = malloc(N * sizeof(*infos));
    VkPipelineRasterizationStateCreateInfo *disabled_raster = calloc(N, sizeof(*disabled_raster));
    bool                             *disabled_vs = calloc(N, sizeof(*disabled_vs));
    StereoDebugCtx                   *dbg_out = calloc(N, sizeof(*dbg_out));
    for (uint32_t i = 0; i < N; i++)
    {
        dbg_out[i].proj_set             = UINT32_MAX;
        dbg_out[i].proj_binding         = UINT32_MAX;
        dbg_out[i].proj_member_mask     = UINT32_MAX;
        dbg_out[i].proj_var             = UINT32_MAX;
    }
    if (!tmp_mod||!tmp_fs_mod||!tst||!infos||!disabled_raster||!disabled_vs) {
        free(tmp_mod); free(tmp_fs_mod); free(tst); free(infos); free(disabled_raster); free(disabled_vs);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    memcpy(infos, pCI, N * sizeof(*infos));
    for (uint32_t p = 0; p < N; p++) {
        STEREO_LOG(
            "PIPE_IN p=%u rp=%p stageCount=%u vs=%d tcs=%d tes=%d pNext=%p",
            p,
            (void*)pCI[p].renderPass,
            pCI[p].stageCount,
            (pCI[p].pVertexInputState != NULL),
            0,
            0,
            pCI[p].pNext);
    }
    const char *dump = stereo_getenv("VKS3D_DUMP_SPIRV");
    static int  dump_n = 0;
    float lo=sd->stereo.left_eye_offset, ro=sd->stereo.right_eye_offset,
          conv=sd->stereo.convergence;
    STEREO_LOG(
        "[PATCH] lo=%f ro=%f flip=%d",
        lo,
        ro,
        sd->stereo.flip_eyes);
    for (uint32_t p=0; p<N; p++) {
        const VkGraphicsPipelineCreateInfo *ci=&pCI[p];
        const VkBaseInStructure *base =
            (const VkBaseInStructure*)ci->pNext;
        uint32_t gpl_flags = 0;
        const VkBaseInStructure *gx=(const VkBaseInStructure *)ci->pNext;
        while (gx)
        {
            if (gx->sType==VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT)
                gpl_flags=((const VkGraphicsPipelineLibraryCreateInfoEXT *)gx)->flags;
            gx=gx->pNext;
        }
        STEREO_LOG("PIPE_GPL_ROUTE p=%u gpl=0x%x",p,gpl_flags);
        uint32_t view_mask = 0;
        bool has_dynamic_rendering = false;
        VkFormat dynamic_color0 = VK_FORMAT_UNDEFINED;
        VkFormat dynamic_depth = VK_FORMAT_UNDEFINED;
        VkFormat dynamic_stencil = VK_FORMAT_UNDEFINED;
        uint32_t dynamic_color_count = 0;
        bool dynamic_rendering_formats_valid = false;
        uint64_t vs_hash = 0;
        uint64_t gs_hash = 0;
        uint64_t fs_hash = 0;
        uint32_t vsm_fs_role = 0;
        for (uint32_t hs = 0; hs < ci->stageCount; hs++)
        {
            StereoShaderCache hash_tmp;
            StereoShaderCache *hash_sc = stereo_stage_spv(sd, &ci->pStages[hs], &hash_tmp);
            if (hash_sc)
            {
                if (ci->pStages[hs].stage == VK_SHADER_STAGE_VERTEX_BIT)
                    vs_hash = hash_spv(hash_sc->spv, hash_sc->words);
                else if (ci->pStages[hs].stage == VK_SHADER_STAGE_GEOMETRY_BIT)
                    gs_hash = hash_spv(hash_sc->spv, hash_sc->words);
                else if (ci->pStages[hs].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
                {
                    fs_hash = hash_spv(hash_sc->spv, hash_sc->words);
                    vsm_fs_role = stereo_classify_vsm_fs(hash_sc->spv, hash_sc->words);
                }
            }
        }
        if (vs_hash && stereo_shader_is_disabled(vs_hash))
        {
            if (ci->pRasterizationState)
            {
                disabled_raster[p] = *ci->pRasterizationState;
                disabled_raster[p].rasterizerDiscardEnable = VK_TRUE;
                infos[p].pRasterizationState = &disabled_raster[p];
                disabled_vs[p] = true;
                STEREO_LOG("SHADER_DISABLED stage=vertex hash=%016llx method=rasterizer_discard gpl=0x%x",(unsigned long long)vs_hash,gpl_flags);
            }
            else
            {
                STEREO_LOG("SHADER_DISABLE_FAILED stage=vertex hash=%016llx reason=no_rasterization_state",(unsigned long long)vs_hash);
            }
        }
        /* ── Safety: Vulkan 1.3 dynamic rendering pipelines may not use pNext ── */
        while (base)
        {
            if (base->sType ==
                VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO)
            {
                const VkPipelineRenderingCreateInfo *ri =
                 (const VkPipelineRenderingCreateInfo*)base;
                VkPipelineRenderingCreateInfo *rw =
                 (VkPipelineRenderingCreateInfo*)base;
                
                /* Dynamic rendering path: if stereo is enabled and the app left
                 * viewMask at 0, promote it to 0x3 so the pipeline is actually
                 * created for multiview. */
                if (sd->stereo.multiview && rw->viewMask == 0) {
                 STEREO_LOG(
                  "PIPE_RENDERING_UPGRADE p=%u viewMask 0x0->0x3 colors=%u depth=%u stencil=%u",
                  p,
                  ri->colorAttachmentCount,
                  ri->depthAttachmentFormat,
                  ri->stencilAttachmentFormat);
                 rw->viewMask = 0x3;
                }
                has_dynamic_rendering = true;
                view_mask = rw->viewMask;
                dynamic_color_count = ri->colorAttachmentCount;
                dynamic_rendering_formats_valid =
                    ri->colorAttachmentCount <= 8 &&
                    (ri->colorAttachmentCount == 0 || ri->pColorAttachmentFormats != NULL);
                dynamic_depth = ri->depthAttachmentFormat;
                dynamic_stencil = ri->stencilAttachmentFormat;
                dynamic_color0 = (dynamic_rendering_formats_valid && ri->colorAttachmentCount > 0) ? ri->pColorAttachmentFormats[0] : VK_FORMAT_UNDEFINED;
                STEREO_LOG(
                    "PIPE_RENDERING_CAPTURE p=%u viewMask=0x%x colors=%u color0=%u depth=%u stencil=%u gpl=0x%x vs_hash=%016llx gs_hash=%016llx fs_hash=%016llx",
                    p,
                    rw->viewMask,
                    ri->colorAttachmentCount,
                    dynamic_color0,
                    ri->depthAttachmentFormat,
                    ri->stencilAttachmentFormat,
                    gpl_flags,
                    (unsigned long long)vs_hash,
                    (unsigned long long)gs_hash,
                    (unsigned long long)fs_hash);
                for (uint32_t ca = 0; dynamic_rendering_formats_valid && ca < ri->colorAttachmentCount; ca++)
                {
                    STEREO_LOG(
                        "PIPE_RENDERING_COLOR p=%u attachment=%u format=%u gpl=0x%x vs_hash=%016llx fs_hash=%016llx",
                        p,
                        ca,
                        ri->pColorAttachmentFormats ? ri->pColorAttachmentFormats[ca] : VK_FORMAT_UNDEFINED,
                        gpl_flags,
                        (unsigned long long)vs_hash,
                        (unsigned long long)fs_hash);
                }
            }
            base = base->pNext;
        }
        bool dynamic_shadow_signature =
            has_dynamic_rendering &&
            dynamic_rendering_formats_valid &&
            (dynamic_color_count == 0 || dynamic_color0 == VK_FORMAT_R32_SFLOAT) &&
            (dynamic_depth == VK_FORMAT_D16_UNORM ||
             dynamic_depth == VK_FORMAT_X8_D24_UNORM_PACK32 ||
             dynamic_depth == VK_FORMAT_D32_SFLOAT ||
             dynamic_depth == VK_FORMAT_D16_UNORM_S8_UINT ||
             dynamic_depth == VK_FORMAT_D24_UNORM_S8_UINT ||
             dynamic_depth == VK_FORMAT_D32_SFLOAT_S8_UINT);
        if (sd->stereo.mono_shadow && dynamic_shadow_signature)
        {
            STEREO_LOG("PIPE_SHADOW_DYNAMIC_SKIP p=%u viewMask=0x%x colors=%u color0=%u depth=%u stencil=%u",p,view_mask,dynamic_color_count,dynamic_color0,dynamic_depth,dynamic_stencil);
            goto PIPE_DECISION_CONTINUE;
        }
        if (sd->stereo.mono_shadow && (vsm_fs_role && (view_mask & 0x3) != 0))
        {
            STEREO_LOG("PIPE_SHADOW_VARIANCE_SKIP p=%u role=0x%x viewMask=0x%x dynamic=%u gpl=0x%x stages=%u",
                p,vsm_fs_role,view_mask,has_dynamic_rendering,gpl_flags,ci->stageCount);
            continue;
        }
        STEREO_LOG(
            "PIPE_ATTACHMENT_CLASSIFY p=%u dynamic=%u viewMask=0x%x colors=%u color0=%u depth=%u stencil=%u shadow_signature=%u vsm_fs_role=0x%x gpl=0x%x vs_hash=%016llx fs_hash=%016llx",
            p,
            has_dynamic_rendering,
            view_mask,
            dynamic_color_count,
            dynamic_color0,
            dynamic_depth,
            dynamic_stencil,
            dynamic_shadow_signature,
            vsm_fs_role,
            gpl_flags,
            (unsigned long long)vs_hash,
            (unsigned long long)fs_hash);
        if (!ci || ci->stageCount == 0 || !ci->pStages) {
            STEREO_LOG(
                "PIPE_EMPTY_STAGE_PIPELINE p=%u rp=%p pNext=%p stageCount=%u pStages=%p isUI=%d isComputeLike=%d",
                p,
                ci ? (void*)ci->renderPass : NULL,
                ci ? (void*)ci->pNext : NULL,
                ci ? ci->stageCount : 0,
                ci ? (void*)ci->pStages : NULL,
                (ci && ci->pVertexInputState == NULL),
                (ci && ci->stageCount == 0));
        }
        if (!ci ||
            ci->stageCount == 0 ||
            !ci->pStages)
        {
            STEREO_LOG("PIPE_INVALID p=%u ci=%p stageCount=%u pStages=%p renderPass=%p",
                       p,
                       (void*)ci,
                       ci ? ci->stageCount : 0,
                       ci ? (void*)ci->pStages : NULL,
                       ci ? (void*)ci->renderPass : NULL);
            continue;
        }
        bool has_vs=false, has_tcs=false, has_tes=false, has_gs=false, has_ms=false, has_fs=false;
        uint32_t vs_stage=~0u, tes_stage=~0u, gs_stage=~0u, ms_stage=~0u, fs_stage=~0u;
        for (uint32_t s=0;s<ci->stageCount;s++) {
            VkShaderStageFlagBits st=ci->pStages[s].stage;
            if (st==VK_SHADER_STAGE_VERTEX_BIT)
                { has_vs=true; vs_stage=s; }
            if (st==VK_SHADER_STAGE_FRAGMENT_BIT)
                { has_fs=true; fs_stage=s; }
            if (st==VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT)
                has_tcs=true;
            if (st==VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)
                { has_tes=true; tes_stage=s; }
            if (st==VK_SHADER_STAGE_GEOMETRY_BIT)
            { has_gs=true; gs_stage=s; }
            if (st==VK_SHADER_STAGE_MESH_BIT_EXT)
            { has_ms=true; ms_stage=s; }
        }
        StereoRenderPassInfo *rpi = NULL;
        bool in_mv_rp = false;
        VkRenderPass pipeline_rp = ci->renderPass;
        if (ci->renderPass != VK_NULL_HANDLE) {
            rpi = stereo_rp_lookup(sd, ci->renderPass);
            in_mv_rp =
                (rpi && rpi->has_multiview) ||
                ((view_mask & 0x3) != 0);
        }
        else if (sd->stereo.multiview && (view_mask & 0x3) != 0) {
            in_mv_rp = true;
        }
        if (in_mv_rp &&
            rpi &&
            rpi->has_multiview &&
            rpi->mv_handle != VK_NULL_HANDLE)
        {
            pipeline_rp = rpi->mv_handle;
            STEREO_LOG(
                "PIPE_MV_RP_SELECT p=%u original=%p mv=%p",
                p,
                (void*)ci->renderPass,
                (void*)pipeline_rp);
        }
        else if (in_mv_rp)
        {
            STEREO_LOG(
                "PIPE_MV_RP_SELECT p=%u original=%p mv=NONE dynamic=%u",
                p,
                (void*)ci->renderPass,
                ci->renderPass == VK_NULL_HANDLE);
        }
        STEREO_LOG(
            "PIPE_DECISION p=%u rp=%p pipeline_rp=%p rpi=%p in_mv=%u view_mask=0x%x stages=%u vs=%u tcs=%u tes=%u gs=%u ms=%u quad=%u",
            p,
            (void*)ci->renderPass,
            (void*)pipeline_rp,
            (void*)rpi,
            (unsigned)in_mv_rp,
            view_mask,
            (unsigned)ci->stageCount,
            (unsigned)has_vs,
            (unsigned)has_tes,
            (unsigned)has_tcs,
            (unsigned)has_gs,
            (unsigned)has_ms,
            (!ci->pVertexInputState ||
                ci->pVertexInputState->vertexBindingDescriptionCount == 0));
        STEREO_LOG(
            "SHADER_TOPOLOGY p=%u rp=%p in_mv=%u stages=%u has_vs=%u vs_stage=%u has_tcs=%u has_tes=%u tes_stage=%u has_gs=%u gs_stage=%u has_ms=%u ms_stage=%u has_fs=%u fs_stage=%u",
            p,
            (void*)ci->renderPass,
            (unsigned)in_mv_rp,
            ci->stageCount,
            (unsigned)has_vs,
            vs_stage,
            (unsigned)has_tcs,
            (unsigned)has_tes,
            tes_stage,
            (unsigned)has_gs,
            gs_stage,
            (unsigned)has_ms,
            ms_stage,
            (unsigned)has_fs,
            fs_stage);
        STEREO_LOG("PIPE_STATE_SIGNATURE p=%u vs_hash=%016llx fs_hash=%016llx gpl=0x%x rp=%p rpi=%p in_mv=%u view_mask=0x%x dynamic=%u colors=%u color0=%u depth_format=%u stencil_format=%u topology=%u primitive_restart=%u depth_state=%u depth_test=%u depth_write=%u depth_compare=%u stencil_test=%u cull=%u front=%u polygon=%u bindings=%u attrs=%u blend_attachments=%u subpass=%u",
            p,
            (unsigned long long)vs_hash,
            (unsigned long long)fs_hash,
            gpl_flags,
            (void*)ci->renderPass,
            (void*)rpi,
            in_mv_rp,
            view_mask,
            has_dynamic_rendering,
            dynamic_color_count,
            dynamic_color0,
            dynamic_depth,
            dynamic_stencil,
            ci->pInputAssemblyState?ci->pInputAssemblyState->topology:UINT32_MAX,
            ci->pInputAssemblyState?ci->pInputAssemblyState->primitiveRestartEnable:0,
            ci->pDepthStencilState!=NULL,
            ci->pDepthStencilState?ci->pDepthStencilState->depthTestEnable:0,
            ci->pDepthStencilState?ci->pDepthStencilState->depthWriteEnable:0,
            ci->pDepthStencilState?ci->pDepthStencilState->depthCompareOp:UINT32_MAX,
            ci->pDepthStencilState?ci->pDepthStencilState->stencilTestEnable:0,
            ci->pRasterizationState?ci->pRasterizationState->cullMode:UINT32_MAX,
            ci->pRasterizationState?ci->pRasterizationState->frontFace:UINT32_MAX,
            ci->pRasterizationState?ci->pRasterizationState->polygonMode:UINT32_MAX,
            ci->pVertexInputState?ci->pVertexInputState->vertexBindingDescriptionCount:UINT32_MAX,
            ci->pVertexInputState?ci->pVertexInputState->vertexAttributeDescriptionCount:UINT32_MAX,
            ci->pColorBlendState?ci->pColorBlendState->attachmentCount:UINT32_MAX,
            ci->subpass);
        if (ci->pVertexInputState && ci->pVertexInputState->pVertexAttributeDescriptions)
        {
            for (uint32_t pa = 0; pa < ci->pVertexInputState->vertexAttributeDescriptionCount; pa++)
            {
                const VkVertexInputAttributeDescription *ad = &ci->pVertexInputState->pVertexAttributeDescriptions[pa];
                STEREO_LOG("PIPE_STATE_ATTR p=%u location=%u binding=%u format=%u offset=%u",p,ad->location,ad->binding,ad->format,ad->offset);
            }
        }
        if (ci->pColorBlendState && ci->pColorBlendState->pAttachments)
        {
            for (uint32_t pb = 0; pb < ci->pColorBlendState->attachmentCount; pb++)
            {
                const VkPipelineColorBlendAttachmentState *ba = &ci->pColorBlendState->pAttachments[pb];
                STEREO_LOG("PIPE_STATE_BLEND p=%u attachment=%u enable=%u src_color=%u dst_color=%u color_op=%u src_alpha=%u dst_alpha=%u alpha_op=%u write_mask=%u",p,pb,ba->blendEnable,ba->srcColorBlendFactor,ba->dstColorBlendFactor,ba->colorBlendOp,ba->srcAlphaBlendFactor,ba->dstAlphaBlendFactor,ba->alphaBlendOp,ba->colorWriteMask);
            }
        }
        for (uint32_t s2 = 0; s2 < ci->stageCount; s2++)
        {
            StereoShaderCache stage_tmp;
            const VkPipelineShaderStageCreateInfo *stage = &ci->pStages[s2];
            const VkShaderModuleCreateInfo *inline_smci = stereo_stage_inline_spv(stage);
            StereoShaderCache *sc = stereo_stage_spv(sd, stage, &stage_tmp);
            uint64_t stage_hash = sc ? hash_spv(sc->spv, sc->words) : 0;
            STEREO_LOG(
                "SHADER_STAGE p=%u index=%u stage=0x%x module=%p cached=%u inline=%u hash=%016llx words=%zu gpl=0x%x",
                p,
                s2,
                stage->stage,
                (void*)stage->module,
                cache_find(sd, stage->module) != NULL,
                inline_smci != NULL,
                (unsigned long long)stage_hash,
                sc ? sc->words : 0,
                gpl_flags);
            if (inline_smci && inline_smci->pCode && inline_smci->codeSize >= 20 && (inline_smci->codeSize & 3) == 0 && stage_hash)
            {
                const char *dump = stereo_getenv("VKS3D_DUMP_SPIRV");
                const char *suffix =
                    stage->stage == VK_SHADER_STAGE_VERTEX_BIT ? "-vs.spv" :
                    stage->stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT ? "-ts.spv" :
                    stage->stage == VK_SHADER_STAGE_GEOMETRY_BIT ? "-gs.spv" :
                    stage->stage == VK_SHADER_STAGE_FRAGMENT_BIT ? "-fs.spv" :
                    stage->stage == VK_SHADER_STAGE_MESH_BIT_EXT ? "-ms.spv" : NULL;
                if (dump && suffix)
                {
                    char path[512];
                    _snprintf_s(path,sizeof(path),_TRUNCATE,"%s\\%016llx%s",dump,(unsigned long long)stage_hash,suffix);
                    FILE *fp = fopen(path,"rb");
                    if (!fp)
                    {
                        fp = fopen(path,"wb");
                        if (fp)
                        {
                            fwrite(inline_smci->pCode,1,inline_smci->codeSize,fp);
                            fclose(fp);
                            STEREO_LOG("INLINE_STAGE_DUMP p=%u index=%u stage=0x%x path=%s words=%zu hash=%016llx",p,s2,stage->stage,path,sc->words,(unsigned long long)stage_hash);
                        }
                    }
                    else
                    {
                        fclose(fp);
                    }
                }
            }
        }
        uint32_t gs_input_count=0;
        uint32_t gs_output_count=0;
        uint32_t gs_input_builtin_count=0;
        uint32_t gs_output_builtin_count=0;
        uint32_t gs_input_mode=~0u;
        uint32_t gs_output_mode=~0u;
        uint32_t gs_output_vertices=0;
        bool gs_has_viewindex=false;
        bool gs_has_emit_vertex=false;
        if(has_gs&&gs_stage!=~0u)
        {
            StereoShaderCache *gs_cache=cache_find(sd,ci->pStages[gs_stage].module);
            if(gs_cache)
            {
                SpvMod gs={0};
                gs.words=gs_cache->spv;
                gs.count=gs_cache->words;
                if(has_gs&&gs_stage!=~0u)
                {
                    StereoShaderCache *gs_cache=cache_find(sd,ci->pStages[gs_stage].module);
                    if(gs_cache&&gs_cache->spv&&gs_cache->words>=5)
                    {
                        SpvMod gs={0};
                        gs.words=gs_cache->spv;
                        gs.count=gs_cache->words;
                        gs.bound=gs.words[3];
                        gs.value_capacity=gs.bound+64;
                        gs.value_from_matrix=calloc(gs.value_capacity,sizeof(uint8_t));
                        gs.is_matrix_type=calloc(gs.value_capacity,sizeof(uint8_t));
                        gs.is_matrix_ptr=calloc(gs.value_capacity,sizeof(uint8_t));
                        gs.is_proj_value=calloc(gs.value_capacity,sizeof(uint8_t));
                        gs.is_view_value=calloc(gs.value_capacity,sizeof(uint8_t));
                        if(gs.value_from_matrix&&gs.is_matrix_type&&gs.is_matrix_ptr&&gs.is_proj_value&&gs.is_view_value)
                        {
                            spv_scan(&gs);
                            gs_hash=hash_spv(gs.words,gs.count);
                            gs_has_viewindex=gs.has_viewindex_builtin;
                            gs_has_emit_vertex=gs.has_emit_vertex;
                            uint32_t gs_entry_id=0;
                            for(uint32_t gi=5;gi<gs.count;)
                            {
                                uint32_t gwc=gs.words[gi]>>16;
                                uint32_t gop=gs.words[gi]&0xffffu;
                                if(!gwc||gwc>gs.count-gi)break;
                                if(gop==SpvOpEntryPoint&&gwc>=4&&gs.words[gi+1]==SpvExecutionModelGeometry)
                                {
                                    gs_entry_id=gs.words[gi+2];
                                    break;
                                }
                                gi+=gwc;
                            }
                            for(uint32_t gi=5;gi<gs.count;)
                            {
                                uint32_t gwc=gs.words[gi]>>16;
                                uint32_t gop=gs.words[gi]&0xffffu;
                                if(!gwc||gwc>gs.count-gi)break;
                                if(gop==SpvOpExecutionMode&&gwc>=3&&gs.words[gi+1]==gs_entry_id)
                                {
                                    uint32_t mode=gs.words[gi+2];
                                    if(mode==SpvExecutionModeInputPoints||mode==SpvExecutionModeInputLines||mode==SpvExecutionModeInputLinesAdjacency||mode==SpvExecutionModeTriangles||mode==SpvExecutionModeInputTrianglesAdjacency)gs_input_mode=mode;
                                    else if(mode==SpvExecutionModeOutputPoints||mode==SpvExecutionModeOutputLineStrip||mode==SpvExecutionModeOutputTriangleStrip)gs_output_mode=mode;
                                    else if(mode==SpvExecutionModeOutputVertices&&gwc>=4)gs_output_vertices=gs.words[gi+3];
                                }
                                gi+=gwc;
                            }
                            for(uint32_t gi=5;gi<gs.count;)
                            {
                                uint32_t gwc=gs.words[gi]>>16;
                                uint32_t gop=gs.words[gi]&0xffffu;
                                if(!gwc||gwc>gs.count-gi)break;
                                if(gop==SpvOpVariable&&gwc>=4)
                                {
                                    uint32_t gid=gs.words[gi+2];
                                    uint32_t storage=gs.words[gi+3];
                                    if(storage==SpvStorageClassInput||storage==SpvStorageClassOutput)
                                    {
                                        bool has_location=false;
                                        bool has_builtin=false;
                                        for(uint32_t di=5;di<gs.count;)
                                        {
                                            uint32_t dwc=gs.words[di]>>16;
                                            uint32_t dop=gs.words[di]&0xffffu;
                                            if(!dwc||dwc>gs.count-di)break;
                                            if(dop==SpvOpDecorate&&dwc>=4&&gs.words[di+1]==gid)
                                            {
                                                if(gs.words[di+2]==SpvDecorationLocation)has_location=true;
                                                if(gs.words[di+2]==SpvDecorationBuiltIn)has_builtin=true;
                                            }
                                            di+=dwc;
                                        }
                                        if(has_location)
                                        {
                                            if(storage==SpvStorageClassInput)gs_input_count++;
                                            else gs_output_count++;
                                        }
                                        if(has_builtin)
                                        {
                                            if(storage==SpvStorageClassInput)gs_input_builtin_count++;
                                            else gs_output_builtin_count++;
                                        }
                                    }
                                }
                                gi+=gwc;
                            }
                            STEREO_LOG("GS_PIPE_CLASSIFY p=%u hash=%016llx inputs=%u outputs=%u input_builtins=%u output_builtins=%u input_mode=%u output_mode=%u output_vertices=%u ui_candidate=%u particle_candidate=%u",p,(unsigned long long)gs_hash,gs_input_count,gs_output_count,gs_input_builtin_count,gs_output_builtin_count,gs_input_mode,gs_output_mode,gs_output_vertices,gs_input_count==7&&gs_output_mode==SpvExecutionModeOutputTriangleStrip&&gs_output_vertices==4,gs_input_count==2);
                        }
                        free_spv_provenance(&gs);
                    }
                }
            }
        }
        for (uint32_t fs_dbg_i = 0; fs_dbg_i < ci->stageCount; fs_dbg_i++) {
            if (ci->pStages[fs_dbg_i].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
                StereoShaderCache *fs_dbg =
                    cache_find(sd, ci->pStages[fs_dbg_i].module);
                if (fs_dbg) {
                    STEREO_LOG(
                        "ALL_FS_SHADER p=%u hash=%016llx words=%zu module=%p quad=%u in_mv=%u",
                        p,
                        (unsigned long long)hash_spv(fs_dbg->spv, fs_dbg->words),
                        fs_dbg->words,
                        (void*)ci->pStages[fs_dbg_i].module,
                        (!ci->pVertexInputState ||
                         ci->pVertexInputState->vertexBindingDescriptionCount == 0),
                        (unsigned)in_mv_rp);
                }
            }
        }
        if (!in_mv_rp)
        {
            STEREO_LOG(
                "Pipe %u: rp=%p not multiview (VS=%d TES=%d stages=%u)",
                p,
                (void*)(uintptr_t)ci->renderPass,
                has_vs,
                has_tes,
                ci->stageCount);
            /* IMPORTANT:
             * Do NOT patch renderpass-based multiview logic for clearly mono pipelines
             * BUT still allow FS quad / UI heuristics to run later
             */
            goto PIPE_DECISION_CONTINUE;
        }
        bool is_quad = !ci->pVertexInputState ||
                       ci->pVertexInputState->vertexBindingDescriptionCount == 0;
        bool vs_fullscreen = false;
        bool vs_quad_fs = false;
        bool vs_matrix_quad = false;
        bool vs_procedural_index_quad = false;
        bool vs_screen_space = false;
        bool vs_background = false;
        bool vs_procedural_sky = false;
        bool vs_pure_quad = false;
        bool vs_uv_quad = false;
        bool vs_matrix_ops = false;
        bool procedural_sky = false;
        bool flatten_sky = false;
        bool force_sky_depth = false;
        bool procedural_quad_pipeline = false;
        if (has_vs && vs_stage != ~0u) {
            StereoShaderCache vs_inline_tmp;
            StereoShaderCache *vs_cache = stereo_stage_spv(sd,&ci->pStages[vs_stage],&vs_inline_tmp);
            if (vs_cache) {
                SpvMod vm = {0};
                vm.words = vs_cache->spv;
                vm.count = vs_cache->words;
                vm.bound = vm.words[3];
                vm.value_capacity = vm.bound + 64;
                vm.value_from_matrix = calloc(vm.value_capacity,sizeof(uint8_t));
                vm.is_matrix_type = calloc(vm.value_capacity,sizeof(uint8_t));
                vm.is_matrix_ptr = calloc(vm.value_capacity,sizeof(uint8_t));
                vm.is_proj_value = calloc(vm.value_capacity,sizeof(uint8_t));
                vm.is_view_value = calloc(vm.value_capacity,sizeof(uint8_t));
                if (vm.value_from_matrix && vm.is_matrix_type && vm.is_matrix_ptr && vm.is_proj_value && vm.is_view_value) {
                    spv_scan(&vm);
                    vs_matrix_ops = vm.has_matrix_ops;
                    bool vs_has_vertex_index = false;
                    for (size_t bi = 5; bi < vs_cache->words;)
                    {
                        uint32_t bw = vs_cache->spv[bi] >> 16;
                        uint32_t bo = vs_cache->spv[bi] & 0xffff;
                        if (!bw || bi + bw > vs_cache->words)
                            break;
                        if (bo == SpvOpDecorate && bw >= 4 &&
                            vs_cache->spv[bi + 2] == SpvDecorationBuiltIn &&
                            vs_cache->spv[bi + 3] == SpvBuiltInVertexIndex)
                            vs_has_vertex_index = true;
                        bi += bw;
                    }
                    bool vs_has_user_output = false;
                    bool vs_has_v3_user_output = false;
                    uint32_t vs_location_id = 0;
                    for (size_t vi = 5; vi < vs_cache->words;)
                    {
                        uint32_t iw = vs_cache->spv[vi] >> 16;
                        uint32_t io = vs_cache->spv[vi] & 0xffff;
                        if (!iw || vi + iw > vs_cache->words)
                            break;
                        if (io == SpvOpDecorate && iw >= 4 && vs_cache->spv[vi + 2] == SpvDecorationLocation)
                        {
                            vs_has_user_output = true;
                            vs_location_id = vs_cache->spv[vi + 1];
                        }
                        vi += iw;
                    }
                    if (vs_location_id)
                    {
                        STEREO_LOG("VS_OUTPUT_SCAN location_id=%u",vs_location_id);
                        for (size_t vi = 5; vi < vs_cache->words;)
                        {
                            uint32_t iw = vs_cache->spv[vi] >> 16;
                            uint32_t io = vs_cache->spv[vi] & 0xffff;
                            if (!iw || vi + iw > vs_cache->words)
                                break;
                            if (io == SpvOpVariable && iw >= 4)
                            {
                                uint32_t var_type = vs_cache->spv[vi + 1];
                                uint32_t var_id = vs_cache->spv[vi + 2];
                                uint32_t storage = vs_cache->spv[vi + 3];
                                if (var_id == vs_location_id)
                                {
                                    STEREO_LOG("VS_OUTPUT_VAR location=%u var=%u type=%u storage=%u",vs_location_id,var_id,var_type,storage);
                                    for (size_t ti = 5; ti < vs_cache->words;)
                                    {
                                        uint32_t tw = vs_cache->spv[ti] >> 16;
                                        uint32_t to = vs_cache->spv[ti] & 0xffff;
                                        if (!tw || ti + tw > vs_cache->words)
                                            break;
                                        if (to == SpvOpTypePointer && tw >= 4)
                                        {
                                            uint32_t pointer_id = vs_cache->spv[ti + 1];
                                            uint32_t pointer_storage = vs_cache->spv[ti + 2];
                                            uint32_t pointee_id = vs_cache->spv[ti + 3];
                                            if (pointer_id == var_type)
                                                STEREO_LOG("VS_OUTPUT_PTR pointer=%u storage=%u pointee=%u match=%u",pointer_id,pointer_storage,pointee_id,pointer_id == var_type && pointer_storage == 3);
                                            if (pointer_id == var_type && pointer_storage == 3)
                                            {
                                                for (size_t vi2 = 5; vi2 < vs_cache->words;)
                                                {
                                                    uint32_t iw2 = vs_cache->spv[vi2] >> 16;
                                                    uint32_t io2 = vs_cache->spv[vi2] & 0xffff;
                                                    if (!iw2 || vi2 + iw2 > vs_cache->words)
                                                        break;
                                                    if (io2 == SpvOpTypeVector && iw2 >= 4)
                                                    {
                                                        uint32_t vector_id = vs_cache->spv[vi2 + 1];
                                                        uint32_t component_id = vs_cache->spv[vi2 + 2];
                                                        uint32_t component_count = vs_cache->spv[vi2 + 3];
                                                        if (vector_id == pointee_id)
                                                            STEREO_LOG("VS_OUTPUT_VEC vector=%u component=%u count=%u match=%u",vector_id,component_id,component_count,vector_id == pointee_id && component_count == 3);
                                                        if (vector_id == pointee_id && component_count == 3)
                                                        {
                                                            vs_has_v3_user_output = true;
                                                            break;
                                                        }
                                                    }
                                                    vi2 += iw2;
                                                }
                                                break;
                                            }
                                        }
                                        ti += tw;
                                    }
                                }
                            }
                            vi += iw;
                        }
                    }
                    STEREO_LOG("VS_OUTPUT_RESULT location=%u has_user=%u has_v3=%u",vs_location_id,vs_has_user_output,vs_has_v3_user_output);
                    /* A VS with user vertex attributes that reads a uniform/storage buffer is
                     * real geometry even when no OpMatrixTimes/OpDot is visible (dp4 helper
                     * functions, e.g. DXVK dxbc output): never a fullscreen quad. */
                    bool vs_attr_buffer = vm.has_buffer_var && vm.has_vertex_attr;
                    bool vs_attr_buffer_position = vs_attr_buffer && !vm.proj_found;
                    bool vs_vector_matrix_geometry = vm.has_vector_matrix_ops && vm.dot_count > 0;
                    vs_quad_fs = !vm.has_matrix_ops && !vm.has_direct_position_write && !vs_attr_buffer_position && !vs_vector_matrix_geometry;
                    vs_matrix_quad = vm.has_matrix_ops && vm.proj_found && vm.has_buffer_var && vm.has_vertex_attr && vm.dot_count >= 4 && !vm.has_direct_position_write && ci->pInputAssemblyState && ci->pInputAssemblyState->topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP && ci->pDepthStencilState && !ci->pDepthStencilState->depthTestEnable && !ci->pDepthStencilState->depthWriteEnable && ci->pRasterizationState && ci->pRasterizationState->cullMode == VK_CULL_MODE_NONE && ci->pVertexInputState && ci->pVertexInputState->vertexBindingDescriptionCount >= 2 && ci->pVertexInputState->vertexAttributeDescriptionCount >= 12;
                    STEREO_LOG("VS_MATRIX_QUAD hash=%016llx candidate=%u matrix=%u proj=%u buffer=%u vertex_attr=%u dot=%u topology=%u depth_test=%u depth_write=%u bindings=%u attrs=%u",(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),vs_matrix_quad,vm.has_matrix_ops,vm.proj_found,vm.has_buffer_var,vm.has_vertex_attr,vm.dot_count,ci->pInputAssemblyState?ci->pInputAssemblyState->topology:UINT32_MAX,ci->pDepthStencilState?ci->pDepthStencilState->depthTestEnable:UINT32_MAX,ci->pDepthStencilState?ci->pDepthStencilState->depthWriteEnable:UINT32_MAX,ci->pVertexInputState?ci->pVertexInputState->vertexBindingDescriptionCount:UINT32_MAX,ci->pVertexInputState?ci->pVertexInputState->vertexAttributeDescriptionCount:UINT32_MAX);
                    vs_procedural_index_quad = vm.exec_model == SpvExecVertex && vs_has_vertex_index && vs_has_user_output && !vs_has_v3_user_output && !vm.has_vertex_attr && !vm.has_buffer_var && !vm.has_matrix_ops && !vm.has_vector_matrix_ops && !vm.has_direct_position_write && !vm.has_v2_position_input && vm.pos_is_block && vm.location0_count == 2 && vs_quad_fs;
                    vs_fullscreen = !vm.has_matrix_ops && !vm.has_direct_position_write && vm.has_v2_position_input && !vs_attr_buffer_position && !vs_vector_matrix_geometry;
                    vs_screen_space = vm.pos_is_block && !vm.has_matrix_ops && vm.has_v2_position_input && !vm.has_emit_vertex && vm.exec_model == SpvExecVertex && !vs_vector_matrix_geometry;
                    bool vs_z_one_position = false;
                    uint32_t vs_position_ptr = 0;
                    uint32_t vs_position_value = 0;
                    uint32_t vs_position_type = 0;
                    uint32_t vs_position_component_type = 0;
                    uint32_t vs_one_const = 0;
                    for (size_t vi = 5; vi < vs_cache->words;)
                    {
                        uint32_t iw = vs_cache->spv[vi] >> 16;
                        uint32_t io = vs_cache->spv[vi] & 0xffff;
                        if (!iw || vi + iw > vs_cache->words)
                            break;
                        if (io == SpvOpTypeVector && iw >= 4 && vs_cache->spv[vi + 3] == 4)
                        {
                            uint32_t vector_id = vs_cache->spv[vi + 1];
                            uint32_t component_type = vs_cache->spv[vi + 2];
                            for (size_t pi = 5; pi < vs_cache->words;)
                            {
                                uint32_t pw = vs_cache->spv[pi] >> 16;
                                uint32_t po = vs_cache->spv[pi] & 0xffff;
                                if (!pw || pi + pw > vs_cache->words)
                                    break;
                                if (po == SpvOpTypePointer && pw >= 4 && vs_cache->spv[pi + 2] == SpvStorageClassOutput && vs_cache->spv[pi + 3] == vector_id)
                                {
                                    uint32_t pointer_id = vs_cache->spv[pi + 1];
                                    for (size_t ai = 5; ai < vs_cache->words;)
                                    {
                                        uint32_t aw = vs_cache->spv[ai] >> 16;
                                        uint32_t ao = vs_cache->spv[ai] & 0xffff;
                                        if (!aw || ai + aw > vs_cache->words)
                                            break;
                                        if (ao == SpvOpAccessChain && aw >= 5 && vs_cache->spv[ai + 1] == pointer_id)
                                        {
                                            uint32_t result_id = vs_cache->spv[ai + 2];
                                            uint32_t index_id = vs_cache->spv[ai + aw - 1];
                                            bool index_zero = false;
                                            for (size_t ci2 = 5; ci2 < vs_cache->words;)
                                            {
                                                uint32_t cw = vs_cache->spv[ci2] >> 16;
                                                uint32_t co = vs_cache->spv[ci2] & 0xffff;
                                                if (!cw || ci2 + cw > vs_cache->words)
                                                    break;
                                                if (co == SpvOpConstant && cw >= 4 && vs_cache->spv[ci2 + 2] == index_id && vs_cache->spv[ci2 + 3] == 0)
                                                {
                                                    index_zero = true;
                                                    break;
                                                }
                                                ci2 += cw;
                                            }
                                            if (index_zero)
                                            {
                                                for (size_t si = 5; si < vs_cache->words;)
                                                {
                                                    uint32_t sw = vs_cache->spv[si] >> 16;
                                                    uint32_t so = vs_cache->spv[si] & 0xffff;
                                                    if (!sw || si + sw > vs_cache->words)
                                                        break;
                                                    if (so == SpvOpStore && sw >= 3 && vs_cache->spv[si + 1] == result_id)
                                                    {
                                                        vs_position_ptr = result_id;
                                                        vs_position_value = vs_cache->spv[si + 2];
                                                        vs_position_type = vector_id;
                                                        vs_position_component_type = component_type;
                                                        break;
                                                    }
                                                    si += sw;
                                                }
                                            }
                                        }
                                        ai += aw;
                                    }
                                }
                                pi += pw;
                            }
                        }
                        vi += iw;
                    }
                    if (vs_position_value && vs_position_component_type)
                    {
                        for (size_t ci2 = 5; ci2 < vs_cache->words;)
                        {
                            uint32_t cw = vs_cache->spv[ci2] >> 16;
                            uint32_t co = vs_cache->spv[ci2] & 0xffff;
                            if (!cw || ci2 + cw > vs_cache->words)
                                break;
                            if (co == SpvOpConstant && cw >= 4 && vs_cache->spv[ci2 + 1] == vs_position_component_type && vs_cache->spv[ci2 + 3] == 0x3f800000)
                            {
                                vs_one_const = vs_cache->spv[ci2 + 2];
                                break;
                            }
                            ci2 += cw;
                        }
                    }
                    if (vs_position_value && vs_one_const)
                    {
                        for (size_t ci2 = 5; ci2 < vs_cache->words;)
                        {
                            uint32_t cw = vs_cache->spv[ci2] >> 16;
                            uint32_t co = vs_cache->spv[ci2] & 0xffff;
                            if (!cw || ci2 + cw > vs_cache->words)
                                break;
                            if (co == SpvOpCompositeConstruct && cw >= 7 && vs_cache->spv[ci2 + 1] == vs_position_type && vs_cache->spv[ci2 + 2] == vs_position_value && vs_cache->spv[ci2 + 5] == vs_one_const && vs_cache->spv[ci2 + 6] == vs_one_const)
                            {
                                vs_z_one_position = true;
                                break;
                            }
                            ci2 += cw;
                        }
                    }
                    vs_background =
                    (vs_quad_fs && vs_has_v3_user_output && !vm.has_v2_position_input && ci->pDepthStencilState && !ci->pDepthStencilState->depthWriteEnable)
                    || (vs_quad_fs && vs_has_user_output && !vm.has_v2_position_input && vs_z_one_position && ci->pDepthStencilState && !ci->pDepthStencilState->depthWriteEnable)
                    || (vs_has_user_output && vm.has_matrix_ops && !vm.has_direct_position_write && ci->pInputAssemblyState && ci->pInputAssemblyState->topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST && ci->pDepthStencilState && !ci->pDepthStencilState->depthWriteEnable && ((!ci->pDepthStencilState->depthTestEnable && ci->pRasterizationState && ci->pRasterizationState->cullMode == VK_CULL_MODE_NONE) || (ci->pRasterizationState && (ci->pRasterizationState->cullMode & VK_CULL_MODE_FRONT_BIT))));
                    vs_uv_quad = vs_quad_fs && vs_has_user_output && !vs_has_v3_user_output && !vm.has_v2_position_input && !vm.has_direct_position_write && vm.location0_count == 2 && vm.screen_value_count == 2 && !vs_z_one_position;
                    vs_procedural_sky = vs_background && vs_quad_fs && !vs_z_one_position;
                    vs_pure_quad = vs_quad_fs && !vs_has_user_output;
                    procedural_sky = vs_procedural_sky && sd->stereo.sky_extend;
                    flatten_sky = vs_background && !vs_procedural_sky && sd->stereo.sky_flatten;
                    force_sky_depth = flatten_sky || procedural_sky;
                    procedural_quad_pipeline = vs_procedural_index_quad && has_fs && gpl_flags == 0 && has_dynamic_rendering && dynamic_color_count == 1 && dynamic_color0 != VK_FORMAT_UNDEFINED && dynamic_depth == VK_FORMAT_UNDEFINED && ci->pDepthStencilState == NULL && ci->pInputAssemblyState && ci->pInputAssemblyState->topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST && ci->pVertexInputState && ci->pVertexInputState->vertexBindingDescriptionCount == 0 && ci->pVertexInputState->vertexAttributeDescriptionCount == 0 && ci->pColorBlendState && ci->pColorBlendState->pAttachments && ci->pColorBlendState->attachmentCount == 1 && !ci->pColorBlendState->pAttachments[0].blendEnable && ci->pColorBlendState->pAttachments[0].colorWriteMask != 0;
                    STEREO_LOG(
                    "VS_ROUTE hash=%016llx fullscreen=%u quad_fs=%u screen_space=%u pure_quad=%u user_output=%u background=%u matrix=%u direct_pos=%u v2_pos=%u",(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),vs_fullscreen,vs_quad_fs,vs_screen_space,vs_pure_quad,vs_has_user_output,vs_background,vm.has_matrix_ops,vm.has_direct_position_write,vm.has_v2_position_input);
                STEREO_LOG("VS_ROUTE_DETAIL hash=%016llx vector_matrix=%u proj=%u buffer_var=%u vertex_attr=%u dot=%u",(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),vm.has_vector_matrix_ops,vm.proj_found,vm.has_buffer_var,vm.has_vertex_attr,vm.dot_count);
                }
                if (sd->stereo.mono_ui)
                {
                    STEREO_LOG("MONO_UI_PIPELINE hash=%016llx depth_state=%u depth_test=%u depth_write=%u depth_compare=%u topology=%u cull=%u front=%u bindings=%u attrs=%u subpass=%u blend_attachments=%u",(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),ci->pDepthStencilState!=NULL,ci->pDepthStencilState?ci->pDepthStencilState->depthTestEnable:0,ci->pDepthStencilState?ci->pDepthStencilState->depthWriteEnable:0,ci->pDepthStencilState?ci->pDepthStencilState->depthCompareOp:0,ci->pInputAssemblyState?ci->pInputAssemblyState->topology:UINT32_MAX,ci->pRasterizationState?ci->pRasterizationState->cullMode:UINT32_MAX,ci->pRasterizationState?ci->pRasterizationState->frontFace:UINT32_MAX,ci->pVertexInputState?ci->pVertexInputState->vertexBindingDescriptionCount:UINT32_MAX,ci->pVertexInputState?ci->pVertexInputState->vertexAttributeDescriptionCount:UINT32_MAX,ci->subpass,ci->pColorBlendState?ci->pColorBlendState->attachmentCount:UINT32_MAX);
                    if (ci->pVertexInputState && ci->pVertexInputState->pVertexAttributeDescriptions)
                    {
                        for (uint32_t ui_a = 0; ui_a < ci->pVertexInputState->vertexAttributeDescriptionCount; ui_a++)
                        {
                            const VkVertexInputAttributeDescription *ui_ad = &ci->pVertexInputState->pVertexAttributeDescriptions[ui_a];
                            STEREO_LOG("MONO_UI_ATTR hash=%016llx location=%u binding=%u format=%u offset=%u",(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),ui_ad->location,ui_ad->binding,ui_ad->format,ui_ad->offset);
                        }
                    }
                    if (ci->pColorBlendState && ci->pColorBlendState->pAttachments)
                    {
                        for (uint32_t ui_bi = 0; ui_bi < ci->pColorBlendState->attachmentCount; ui_bi++)
                        {
                            const VkPipelineColorBlendAttachmentState *ui_ba = &ci->pColorBlendState->pAttachments[ui_bi];
                            STEREO_LOG("MONO_UI_BLEND hash=%016llx attachment=%u enable=%u src_color=%u dst_color=%u color_op=%u src_alpha=%u dst_alpha=%u alpha_op=%u write_mask=%u",(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),ui_bi,ui_ba->blendEnable,ui_ba->srcColorBlendFactor,ui_ba->dstColorBlendFactor,ui_ba->colorBlendOp,ui_ba->srcAlphaBlendFactor,ui_ba->dstAlphaBlendFactor,ui_ba->alphaBlendOp,ui_ba->colorWriteMask);
                        }
                    }
                }
                bool mono_ui_menu_background = false;
                if (ci->pVertexInputState && ci->pVertexInputState->vertexAttributeDescriptionCount == 2 && ci->pVertexInputState->pVertexAttributeDescriptions && ci->pVertexInputState->vertexBindingDescriptionCount == 1)
                {
                    bool has_position = false;
                    bool has_color = false;
                    for (uint32_t ui_a = 0; ui_a < ci->pVertexInputState->vertexAttributeDescriptionCount; ui_a++)
                    {
                        const VkVertexInputAttributeDescription *ui_ad = &ci->pVertexInputState->pVertexAttributeDescriptions[ui_a];
                        if (ui_ad->location == 0 && ui_ad->binding == 0 && ui_ad->format == VK_FORMAT_R32G32B32_SFLOAT && ui_ad->offset == 0) has_position = true;
                        if (ui_ad->location == 5 && ui_ad->binding == 0 && ui_ad->format == VK_FORMAT_R8G8B8A8_UNORM && ui_ad->offset == 12) has_color = true;
                    }
                    mono_ui_menu_background = has_position && has_color;
                }
                if (sd->stereo.mono_ui)
                {
                    STEREO_LOG("MONO_UI_CLASSIFY hash=%016llx menu_bg=%u quad_fs=%u matrix=%u direct_pos=%u screen_space=%u depth_state=%u depth_test=%u depth_write=%u bindings=%u attrs=%u",(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),mono_ui_menu_background,vs_quad_fs,vm.has_matrix_ops,vm.has_direct_position_write,vs_screen_space,ci->pDepthStencilState!=NULL,ci->pDepthStencilState?ci->pDepthStencilState->depthTestEnable:0,ci->pDepthStencilState?ci->pDepthStencilState->depthWriteEnable:0,ci->pVertexInputState?ci->pVertexInputState->vertexBindingDescriptionCount:0,ci->pVertexInputState?ci->pVertexInputState->vertexAttributeDescriptionCount:0);
                }
                bool mono_ui_depth_disabled=ci->pDepthStencilState&&!ci->pDepthStencilState->depthTestEnable&&!ci->pDepthStencilState->depthWriteEnable;
                bool mono_ui_alpha_blend=false;
                if(ci->pColorBlendState&&ci->pColorBlendState->pAttachments&&ci->pColorBlendState->attachmentCount>0)
                {
                    const VkPipelineColorBlendAttachmentState *ba=&ci->pColorBlendState->pAttachments[0];
                    mono_ui_alpha_blend=ba->blendEnable&&ba->colorWriteMask!=0&&ba->srcColorBlendFactor==VK_BLEND_FACTOR_SRC_ALPHA&&ba->dstColorBlendFactor==VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                }
                bool mono_ui_shared_screen_pipeline=vs_screen_space&&ci->pVertexInputState&&ci->pVertexInputState->vertexBindingDescriptionCount==1&&ci->pVertexInputState->vertexAttributeDescriptionCount==13;
                bool mono_ui_shared_screen_candidate=sd->stereo.mono_ui&&mono_ui_shared_screen_pipeline&&mono_ui_depth_disabled&&mono_ui_alpha_blend;
                bool mono_ui_passthrough_pipeline=ci->pDepthStencilState&&!ci->pDepthStencilState->depthTestEnable&&ci->pVertexInputState&&ci->pVertexInputState->vertexBindingDescriptionCount==1&&ci->pVertexInputState->vertexAttributeDescriptionCount==3&&ci->pInputAssemblyState&&ci->pInputAssemblyState->topology==VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST&&mono_ui_alpha_blend;
                bool mono_ui_passthrough_vs=vm.exec_model==SpvExecVertex&&vm.pos_is_block&&vm.has_v2_position_input&&!vm.has_matrix_ops&&!vm.has_vector_matrix_ops&&!vm.proj_found&&vm.dot_count==0&&!vm.has_direct_position_write&&!vm.has_emit_vertex&&vm.screen_has_zw_use;
                bool mono_ui_always_depth_attrs=false;
                if(ci->pVertexInputState&&ci->pVertexInputState->pVertexAttributeDescriptions&&ci->pVertexInputState->vertexBindingDescriptionCount==1&&ci->pVertexInputState->vertexAttributeDescriptionCount==3)
                {
                    bool has_position=false;
                    bool has_color=false;
                    bool has_texcoord=false;
                    for(uint32_t ui_a=0;ui_a<ci->pVertexInputState->vertexAttributeDescriptionCount;ui_a++)
                    {
                        const VkVertexInputAttributeDescription *ui_ad=&ci->pVertexInputState->pVertexAttributeDescriptions[ui_a];
                        if(ui_ad->location==0&&ui_ad->binding==0&&ui_ad->format==VK_FORMAT_R32G32B32_SFLOAT&&ui_ad->offset==0)has_position=true;
                        if(ui_ad->location==1&&ui_ad->binding==0&&ui_ad->format==VK_FORMAT_R8G8B8A8_UNORM&&ui_ad->offset==12)has_color=true;
                        if(ui_ad->location==2&&ui_ad->binding==0&&ui_ad->offset==16)has_texcoord=true;
                    }
                    mono_ui_always_depth_attrs=has_position&&has_color&&has_texcoord;
                }
                bool mono_ui_always_depth_pipeline=ci->pDepthStencilState&&ci->pDepthStencilState->depthTestEnable&&!ci->pDepthStencilState->depthWriteEnable&&ci->pDepthStencilState->depthCompareOp==VK_COMPARE_OP_ALWAYS&&ci->pRasterizationState&&ci->pRasterizationState->cullMode==VK_CULL_MODE_NONE&&ci->pInputAssemblyState&&ci->pInputAssemblyState->topology==VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST&&mono_ui_always_depth_attrs&&ci->pColorBlendState&&ci->pColorBlendState->pAttachments&&ci->pColorBlendState->attachmentCount>0&&!ci->pColorBlendState->pAttachments[0].blendEnable&&ci->pColorBlendState->pAttachments[0].colorWriteMask!=0;
                bool mono_ui_always_depth_vs=vm.exec_model==SpvExecVertex&&vm.proj_found&&vm.dot_count>=8&&vm.has_direct_position_write&&vm.location0_count==4&&vm.screen_value_count==4&&vm.screen_has_zw_use&&!vm.has_emit_vertex;
                bool mono_ui_gs_signature=gs_input_count==7&&gs_output_mode==SpvExecutionModeOutputTriangleStrip&&gs_output_vertices==4;
                bool mono_ui_gs_pipeline_state=ci->pDepthStencilState&&!ci->pDepthStencilState->depthTestEnable&&ci->pVertexInputState&&ci->pVertexInputState->vertexBindingDescriptionCount==1&&ci->pVertexInputState->vertexAttributeDescriptionCount==7;
                bool mono_ui_gs_candidate=sd->stereo.mono_ui&&has_gs&&mono_ui_gs_signature&&mono_ui_gs_pipeline_state;
                bool mono_shadow_gs_signature=has_gs&&gs_has_emit_vertex&&gs_input_mode==SpvExecutionModeInputLinesAdjacency&&gs_output_mode==SpvExecutionModeOutputTriangleStrip&&gs_output_vertices==6&&gs_input_builtin_count==2&&gs_output_builtin_count==2;
                bool mono_shadow_vs_signature=vm.exec_model==SpvExecVertex&&vm.has_direct_position_write&&vm.has_vertex_attr&&vm.has_buffer_var&&!vm.has_matrix_ops;
                bool mono_shadow_pipeline_state=ci->pDepthStencilState&&ci->pDepthStencilState->depthTestEnable&&ci->pDepthStencilState->depthWriteEnable&&(ci->pDepthStencilState->depthCompareOp==VK_COMPARE_OP_LESS||ci->pDepthStencilState->depthCompareOp==VK_COMPARE_OP_LESS_OR_EQUAL)&&ci->pRasterizationState&&ci->pRasterizationState->cullMode==VK_CULL_MODE_FRONT_BIT&&ci->pColorBlendState&&ci->pColorBlendState->pAttachments&&ci->pColorBlendState->attachmentCount>0&&!ci->pColorBlendState->pAttachments[0].blendEnable;
                bool mono_shadow_gs_candidate=sd->stereo.mono_shadow&&mono_shadow_gs_signature&&mono_shadow_vs_signature&&mono_shadow_pipeline_state;
                if(sd->stereo.mono_shadow)
                    STEREO_LOG("MONO_SHADOW_GS_GATE candidate=%u gs_hash=%016llx vs_hash=%016llx gs_signature=%u vs_signature=%u pipeline_state=%u viewindex=%u emit=%u input_mode=%u output_mode=%u output_vertices=%u input_builtins=%u output_builtins=%u depth_test=%u depth_write=%u depth_compare=%u cull=%u blend=%d",
                        mono_shadow_gs_candidate,(unsigned long long)gs_hash,(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),mono_shadow_gs_signature,mono_shadow_vs_signature,mono_shadow_pipeline_state,gs_has_viewindex,gs_has_emit_vertex,gs_input_mode,gs_output_mode,gs_output_vertices,gs_input_builtin_count,gs_output_builtin_count,ci->pDepthStencilState?ci->pDepthStencilState->depthTestEnable:0,ci->pDepthStencilState?ci->pDepthStencilState->depthWriteEnable:0,ci->pDepthStencilState?ci->pDepthStencilState->depthCompareOp:0,ci->pRasterizationState?ci->pRasterizationState->cullMode:0,ci->pColorBlendState&&ci->pColorBlendState->pAttachments&&ci->pColorBlendState->attachmentCount>0?ci->pColorBlendState->pAttachments[0].blendEnable:-1);
                if(mono_shadow_gs_candidate)
                {
                    STEREO_LOG("PIPE_SHADOW_GS_SKIP p=%u gs_hash=%016llx vs_hash=%016llx viewindex=%u reason=geometry_shadow_signature",p,(unsigned long long)gs_hash,(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),gs_has_viewindex);
                    goto PIPE_DECISION_CONTINUE;
                }
                bool mono_shadow_receiver_vs=vm.exec_model==SpvExecVertex&&vm.has_vertex_attr&&vm.has_buffer_var&&vm.has_matrix_ops&&vm.has_v2_position_input&&vm.pos_is_block&&vm.location0_count==4&&vm.screen_value_count==2&&!vm.screen_has_zw_use&&vm.dot_count==2&&!vm.has_emit_vertex;
                bool mono_shadow_receiver_fs=false;
                StereoShaderCache mono_shadow_receiver_fs_tmp;
                if(has_fs&&fs_stage!=~0u)
                {
                    StereoShaderCache *mfs=stereo_stage_spv(sd,&ci->pStages[fs_stage],&mono_shadow_receiver_fs_tmp);
                    if(mfs)
                        mono_shadow_receiver_fs=stereo_fs_shadow_receiver_signature(mfs->spv,mfs->words);
                }
                bool mono_shadow_receiver_attrs=false;
                if(ci->pVertexInputState&&ci->pVertexInputState->pVertexAttributeDescriptions&&ci->pVertexInputState->vertexBindingDescriptionCount==1&&ci->pVertexInputState->vertexAttributeDescriptionCount==4)
                {
                    static const uint32_t expected_offsets[4]={0,12,44,52};
                    uint32_t attr_mask=0;
                    for(uint32_t a=0;a<4;a++)
                    {
                        const VkVertexInputAttributeDescription *ad=&ci->pVertexInputState->pVertexAttributeDescriptions[a];
                        if(ad->location<4&&ad->binding==0&&ad->offset==expected_offsets[ad->location])
                            attr_mask|=1u<<ad->location;
                    }
                    mono_shadow_receiver_attrs=attr_mask==0xf;
                }
                bool mono_shadow_receiver_state=ci->pDepthStencilState&&ci->pDepthStencilState->depthTestEnable&&ci->pDepthStencilState->depthWriteEnable&&(ci->pDepthStencilState->depthCompareOp==VK_COMPARE_OP_LESS||ci->pDepthStencilState->depthCompareOp==VK_COMPARE_OP_LESS_OR_EQUAL)&&ci->pRasterizationState&&ci->pRasterizationState->cullMode==VK_CULL_MODE_NONE&&ci->pInputAssemblyState&&ci->pInputAssemblyState->topology==VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST&&ci->pColorBlendState&&ci->pColorBlendState->pAttachments&&ci->pColorBlendState->attachmentCount==1&&!ci->pColorBlendState->pAttachments[0].blendEnable&&ci->pColorBlendState->pAttachments[0].colorWriteMask==VK_COLOR_COMPONENT_R_BIT;
                bool mono_shadow_receiver_candidate=sd->stereo.mono_shadow&&in_mv_rp&&!has_gs&&!has_tes&&!has_tcs&&!has_ms&&mono_shadow_receiver_vs&&mono_shadow_receiver_fs&&mono_shadow_receiver_attrs&&mono_shadow_receiver_state;
                if(sd->stereo.mono_shadow)
                    STEREO_LOG("MONO_SHADOW_RECEIVER_GATE candidate=%u vs=%u fs=%u attrs=%u state=%u view_mask=0x%x matrix=%u buffer=%u vertex_attr=%u v2pos=%u loc0=%u screen=%u zw=%u dots=%u",
                        mono_shadow_receiver_candidate,mono_shadow_receiver_vs,mono_shadow_receiver_fs,mono_shadow_receiver_attrs,mono_shadow_receiver_state,view_mask,vm.has_matrix_ops,vm.has_buffer_var,vm.has_vertex_attr,vm.has_v2_position_input,vm.location0_count,vm.screen_value_count,vm.screen_has_zw_use,vm.dot_count);
                if(mono_shadow_receiver_candidate)
                {
                    STEREO_LOG("PIPE_SHADOW_RECEIVER_SKIP p=%u vs_hash=%016llx fs_hash=%016llx reason=skinned_shadow_receiver_signature",
                        p,(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),(unsigned long long)hash_spv(mono_shadow_receiver_fs_tmp.spv,mono_shadow_receiver_fs_tmp.words));
                    free_spv_provenance(&vm);
                    goto PIPE_DECISION_CONTINUE;
                }
                bool mono_ui_always_depth_ui_state=ci->pDepthStencilState&&ci->pDepthStencilState->depthTestEnable&&!ci->pDepthStencilState->depthWriteEnable&&ci->pDepthStencilState->depthCompareOp==VK_COMPARE_OP_ALWAYS&&ci->pInputAssemblyState&&ci->pInputAssemblyState->topology==VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                bool mono_ui_unprojected_vs=spv_vs_unprojected_attr_only(&vm);
                bool mono_ui_multistream_pipeline=mono_ui_depth_disabled&&mono_ui_alpha_blend&&ci->pInputAssemblyState&&ci->pInputAssemblyState->topology==VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST&&ci->pVertexInputState&&ci->pVertexInputState->vertexBindingDescriptionCount==2&&ci->pVertexInputState->vertexAttributeDescriptionCount>=16;
                bool mono_ui_multistream_vs=vm.exec_model==SpvExecVertex&&vm.pos_is_block&&vm.has_matrix_ops&&vm.has_vector_matrix_ops&&vm.proj_found&&vm.dot_count>=8&&vm.has_vertex_attr&&vm.has_buffer_var;
                bool mono_ui_multistream_candidate=sd->stereo.mono_ui&&!has_gs&&mono_ui_multistream_pipeline&&mono_ui_multistream_vs;
                if(sd->stereo.mono_ui)
                    STEREO_LOG("MONO_UI_MULTISTREAM hash=%016llx pipeline=%u shader=%u candidate=%u bindings=%u attrs=%u depth_disabled=%u alpha_blend=%u matrix=%u vmatrix=%u proj=%u dots=%u pos_block=%u",(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),mono_ui_multistream_pipeline,mono_ui_multistream_vs,mono_ui_multistream_candidate,ci->pVertexInputState?ci->pVertexInputState->vertexBindingDescriptionCount:0,ci->pVertexInputState?ci->pVertexInputState->vertexAttributeDescriptionCount:0,mono_ui_depth_disabled,mono_ui_alpha_blend,vm.has_matrix_ops,vm.has_vector_matrix_ops,vm.proj_found,vm.dot_count,vm.pos_is_block);
                STEREO_LOG("MONO_UI_UNPROJECTED hash=%016llx unprojected=%u buffer_var=%u vertex_attr=%u matrix=%u dots=%u depth_disabled=%u",(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),mono_ui_unprojected_vs,vm.has_buffer_var,vm.has_vertex_attr,vm.has_matrix_ops,vm.dot_count,mono_ui_depth_disabled);
                bool mono_ui_vs_candidate=sd->stereo.mono_ui&&(mono_ui_shared_screen_candidate||(mono_ui_depth_disabled&&((vs_screen_space&&!mono_ui_shared_screen_pipeline)||(mono_ui_menu_background&&vs_quad_fs&&!vm.has_matrix_ops&&!vm.has_direct_position_write)||mono_ui_unprojected_vs))||(mono_ui_passthrough_vs&&mono_ui_passthrough_pipeline)||(mono_ui_always_depth_vs&&mono_ui_always_depth_ui_state)||mono_ui_multistream_candidate);
                STEREO_LOG("PIPELINE_UI_GATE hash=%016llx gs_hash=%016llx mono_ui=%u has_gs=%u gs_inputs=%u gs_signature=%u gs_state=%u gs_skip=%u vs_skip=%u depth_test=%u depth_write=%u bindings=%u attrs=%u screen_space=%u shared_screen=%u shared_screen_candidate=%u menu_bg=%u quad_fs=%u matrix=%u direct_pos=%u passthrough_vs=%u passthrough_pipeline=%u alpha_blend=%u always_depth_vs=%d always_depth_pipeline=%d always_depth_attrs=%d depth_compare=%d cull=%d blend0=%d index_attrs=%u",(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),(unsigned long long)gs_hash,sd->stereo.mono_ui,has_gs,gs_input_count,mono_ui_gs_signature,mono_ui_gs_pipeline_state,mono_ui_gs_candidate,mono_ui_vs_candidate,ci->pDepthStencilState?ci->pDepthStencilState->depthTestEnable:0,ci->pDepthStencilState?ci->pDepthStencilState->depthWriteEnable:0,ci->pVertexInputState?ci->pVertexInputState->vertexBindingDescriptionCount:0,ci->pVertexInputState?ci->pVertexInputState->vertexAttributeDescriptionCount:0,vs_screen_space,mono_ui_shared_screen_pipeline,mono_ui_shared_screen_candidate,mono_ui_menu_background,vs_quad_fs,vm.has_matrix_ops,vm.has_direct_position_write,mono_ui_passthrough_vs,mono_ui_passthrough_pipeline,mono_ui_alpha_blend,mono_ui_always_depth_vs,mono_ui_always_depth_pipeline,mono_ui_always_depth_attrs,ci->pDepthStencilState?ci->pDepthStencilState->depthCompareOp:-1,ci->pRasterizationState?ci->pRasterizationState->cullMode:VK_CULL_MODE_FLAG_BITS_MAX_ENUM,ci->pColorBlendState&&ci->pColorBlendState->pAttachments&&ci->pColorBlendState->attachmentCount>0?ci->pColorBlendState->pAttachments[0].blendEnable:-1,ci->pVertexInputState?ci->pVertexInputState->vertexAttributeDescriptionCount:0);
                if(mono_ui_gs_candidate||mono_ui_vs_candidate)
                {
                        STEREO_LOG("PIPELINE_UI_CANDIDATE hash=%016llx gs_hash=%016llx gs_inputs=%u gs_candidate=%u screen_space=%u depth_test=%u depth_write=%u depth_compare=%u topology=%u cull=%u front=%u bindings=%u attrs=%u subpass=%u matrix=%u vmatrix=%u v2pos=%u dots=%u",
                            (unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),(unsigned long long)gs_hash,gs_input_count,mono_ui_gs_candidate,vs_screen_space,ci->pDepthStencilState?ci->pDepthStencilState->depthTestEnable:0,ci->pDepthStencilState?ci->pDepthStencilState->depthWriteEnable:0,ci->pDepthStencilState?ci->pDepthStencilState->depthCompareOp:0,ci->pInputAssemblyState?ci->pInputAssemblyState->topology:0,ci->pRasterizationState?ci->pRasterizationState->cullMode:0,ci->pRasterizationState?ci->pRasterizationState->frontFace:0,ci->pVertexInputState?ci->pVertexInputState->vertexBindingDescriptionCount:0,ci->pVertexInputState?ci->pVertexInputState->vertexAttributeDescriptionCount:0,ci->subpass,vm.has_matrix_ops,vm.has_vector_matrix_ops,vm.has_v2_position_input,vm.dot_count);
                        STEREO_LOG("PIPELINE_UI_SKIP hash=%016llx gs_hash=%016llx gs_inputs=%u gs_skip=%u screen_space=%u depth_test=%u depth_write=%u matrix=%u vmatrix=%u v2pos=%u dots=%u",(unsigned long long)hash_spv(vs_cache->spv,vs_cache->words),(unsigned long long)gs_hash,gs_input_count,mono_ui_gs_candidate,vs_screen_space,ci->pDepthStencilState?ci->pDepthStencilState->depthTestEnable:0,ci->pDepthStencilState?ci->pDepthStencilState->depthWriteEnable:0,vm.has_matrix_ops,vm.has_vector_matrix_ops,vm.has_v2_position_input,vm.dot_count);
                        goto PIPE_DECISION_CONTINUE;
                    }
                free_spv_provenance(&vm);
            }
        }
        bool fs_fragcoord_sample = false;
        bool fs_stereo_dref_sample = false;
        bool fs_image_sample = false;
        bool fs_v2_input_sample = false;
        bool fs_arrayed_sample = false;
        bool vs_position_transform = false;
        StereoShaderCache fs_probe_tmp;
        StereoShaderCache vs_probe_tmp;
        if (has_fs && fs_stage != ~0u)
        {
            StereoShaderCache *fs_probe =
                stereo_stage_spv(sd,&ci->pStages[fs_stage],&fs_probe_tmp);
            if (fs_probe)
            {
                fs_fragcoord_sample =
                    stereo_fs_uses_fragcoord_sample(fs_probe->spv,fs_probe->words);
                fs_stereo_dref_sample =
                    stereo_fs_uses_stereo_dref_sample(fs_probe->spv,fs_probe->words);
                fs_image_sample =
                    stereo_fs_uses_image_sample(fs_probe->spv,fs_probe->words);
                fs_v2_input_sample =
                    stereo_fs_uses_v2_input_sample_coord(fs_probe->spv,fs_probe->words);
                fs_arrayed_sample =
                    stereo_fs_uses_arrayed_image_sample(fs_probe->spv,fs_probe->words);
            }
        }
        if (has_vs && vs_stage != ~0u)
        {
            StereoShaderCache *vs_probe =
            stereo_stage_spv(sd,&ci->pStages[vs_stage],&vs_probe_tmp);
            if (vs_probe)
                vs_position_transform =
            stereo_vs_uses_transformed_position(vs_probe->spv,vs_probe->words);
        }
        STEREO_LOG("FS_GATE p=%u quad=%u vs_fullscreen=%u vs_quad_fs=%u has_vs=%u has_fs=%u in_mv=%u ms=%u gs=%u tes=%u tcs=%u fs_stage=%u stages=%u fs_fragcoord_sample=%u fs_stereo_dref_sample=%u fs_image_sample=%u fs_v2_input_sample=%u fs_arrayed_sample=%u vs_matrix_ops=%u vs_position_transform=%u",p,is_quad,vs_fullscreen,vs_quad_fs,has_vs,has_fs,in_mv_rp,has_ms,has_gs,has_tes,has_tcs,fs_stage,ci->stageCount,fs_fragcoord_sample,fs_stereo_dref_sample,fs_image_sample,fs_v2_input_sample,fs_arrayed_sample,vs_matrix_ops,vs_position_transform);
        STEREO_LOG("ROUTE_SHADERS p=%u vs_hash=%016llx fs_hash=%016llx in_mv=%u quad=%u vs_fullscreen=%u",(unsigned)p,(unsigned long long)((has_vs && vs_stage != ~0u && cache_find(sd,ci->pStages[vs_stage].module)) ? hash_spv(cache_find(sd,ci->pStages[vs_stage].module)->spv,cache_find(sd,ci->pStages[fs_stage].module) ? cache_find(sd,ci->pStages[fs_stage].module)->words : 0) : 0),(unsigned long long)((has_fs && fs_stage != ~0u && cache_find(sd,ci->pStages[fs_stage].module)) ? hash_spv(cache_find(sd,ci->pStages[fs_stage].module)->spv,cache_find(sd,ci->pStages[fs_stage].module)->words) : 0),in_mv_rp,is_quad,vs_fullscreen);
        if ((vs_fullscreen || is_quad || fs_fragcoord_sample || fs_stereo_dref_sample || (fs_image_sample && fs_v2_input_sample && vs_matrix_ops) || (fs_image_sample && vs_position_transform && !fs_arrayed_sample) || (!has_vs && (gpl_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT) != 0)) &&
            !has_ms &&
            !has_gs &&
            !has_tes &&
            !has_tcs &&
            in_mv_rp &&
            ci->stageCount > 0 &&
            fs_stage != ~0u)
        {
            /* Find FS stage */
            uint32_t fs_s = ~0u;
            for (uint32_t s2 = 0; s2 < ci->stageCount; s2++)
            {
                if (ci->pStages[s2].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
                {
                    fs_s = s2;
                    break;
                }
            }
            if (fs_s == ~0u)
            {
                STEREO_LOG("Pipe %u: quad but no FS stage", p);
                continue;
            }
            StereoShaderCache *fs_cache =
                cache_find(sd, ci->pStages[fs_s].module);
            StereoShaderCache inline_fs_cache = {0};
            const VkShaderModuleCreateInfo *fs_inline =
            stereo_stage_inline_spv(&ci->pStages[fs_s]);
            if (!fs_cache && fs_inline && fs_inline->pCode &&
                fs_inline->codeSize >= 20 &&
                (fs_inline->codeSize & 3) == 0)
            {
                inline_fs_cache.spv = (uint32_t *)fs_inline->pCode;
                inline_fs_cache.words = fs_inline->codeSize / 4;
                fs_cache = &inline_fs_cache;
                STEREO_LOG("INLINE_SPV stage=FS p=%u codeSize=%zu words=%zu hash=%016llx",
                    p,
                    fs_inline->codeSize,
                    inline_fs_cache.words,
                    (unsigned long long)hash_spv(inline_fs_cache.spv,
                    inline_fs_cache.words));
            }
            if (!fs_cache)
            {
                STEREO_LOG(
                    "PIPE_MODULE_MISS stage=0x%x module=%p renderPass=%p pipeline=%u",
                    ci->pStages[fs_s].stage,
                    (void *)ci->pStages[fs_s].module,
                    (void *)ci->renderPass,
                    p);
                for (uint32_t k = 0; k < sd->shader_cache_count; ++k)
                {
                    STEREO_LOG(
                        "CACHE_HANDLE[%u] module=%p hash=%016llx words=%zu",
                        k,
                        (void *)sd->shader_cache[k].handle,
                        (unsigned long long)hash_spv(
                            sd->shader_cache[k].spv,
                            sd->shader_cache[k].words),
                        sd->shader_cache[k].words);
                }
                continue;
            }
            uint64_t spv_hash =
                hash_spv(fs_cache->spv, fs_cache->words);
            uint32_t pipeline_has_mv =
                (rpi != NULL) ? (uint32_t)rpi->has_multiview : 0;
            STEREO_LOG(
                "FS_PATCH_DECISION "
                "pipe=%u "
                "rp=%p "
                "subpass=%u "
                "is_quad=%u "
                "pipeline_mv=%u "
                "has_fs=%u "
                "fs_hash=%016llx "
                "cache=%p "
                "stageFlags=0x%x",
                p,
                (void *)ci->renderPass,
                ci->subpass,
                is_quad,
                pipeline_has_mv,
                (fs_s != ~0u),
                (unsigned long long)spv_hash,
                (void *)fs_cache,
                ci->pStages[fs_s].stage);
            STEREO_LOG(
                "QUAD_FS_SHADER p=%u hash=%016llx words=%zu module=%p",
                p,
                (unsigned long long)spv_hash,
                fs_cache->words,
                (void *)ci->pStages[fs_s].module);
            STEREO_LOG(
                "SHADER_MODULE stage=FS hash=%016llx words=%zu module=%p",
                (unsigned long long)spv_hash,
                fs_cache->words,
                (void *)ci->pStages[fs_s].module);
            STEREO_LOG(
                "FS_PATCH_MODULE hash=%016llx words=%zu fs_module=%p vs_stage=%u vs_module=%p",
                (unsigned long long)spv_hash,
                fs_cache->words,
                (void *)ci->pStages[fs_s].module,
                vs_stage,
                (void *)(has_vs ? ci->pStages[vs_stage].module : VK_NULL_HANDLE));
            if (dump)
            {
                char dp[512];

                _snprintf(
                    dp,
                    sizeof(dp) - 1,
                    "%s\\%016llx-fs.spv",
                    dump,
                    (unsigned long long)spv_hash);

                FILE *f = fopen(dp, "rb");
                if (!f)
                {
                    f = fopen(dp, "wb");
                    if (f)
                    {
                        fwrite(
                            fs_cache->spv,
                            4,
                            fs_cache->words,
                            f);
                        fclose(f);
                    }
                }
                else
                {
                    fclose(f);
                }
            }
            uint32_t *patched = NULL; size_t pc2 = 0;
            STEREO_LOG(
                "FS_PATCH_BEGIN hash=%016llx",
                (unsigned long long)spv_hash);
            STEREO_LOG(
                "PATCHING_FS hash=%016llx",
                (unsigned long long)spv_hash);
            STEREO_LOG(
                "CALLING spirv_patch_stereo_fs hash=%016llx words=%zu",
                (unsigned long long)spv_hash,
                fs_cache->words);
            /*
             * Analyze FS projection UBO usage.
             *
             * SSAO/reconstruction shaders often use the projection matrix
             * only in the fragment stage, so VS metadata is insufficient.
             */
            {
                SpvMod fm = {0};
                fm.words = fs_cache->spv;
                fm.count = fs_cache->words;
                fm.bound = fm.words[3];
                fm.value_capacity = fm.bound + 64;
                fm.value_from_matrix =
                    calloc(fm.value_capacity, sizeof(uint8_t));
                fm.is_matrix_type =
                    calloc(fm.value_capacity, sizeof(uint8_t));
                fm.is_matrix_ptr =
                    calloc(fm.value_capacity, sizeof(uint8_t));
                fm.is_proj_value =
                    calloc(fm.value_capacity, sizeof(uint8_t));
                fm.is_view_value =
                    calloc(fm.value_capacity, sizeof(uint8_t));
                if (fm.value_from_matrix &&
                    fm.is_matrix_type &&
                    fm.is_matrix_ptr &&
                    fm.is_proj_value &&
                    fm.is_view_value)
                {
                    spv_scan(&fm);
                    if (fm.proj_found)
                    {
                        dbg_out[p].has_proj_ubo = true;
                        dbg_out[p].proj_set = fm.proj_set;
                        dbg_out[p].proj_binding = fm.proj_binding;
                        dbg_out[p].proj_member_mask =
                            fm.proj_member_mask;
                        dbg_out[p].proj_var = fm.proj_var;
                        STEREO_LOG(
                            "FS_PROJ_FOUND hash=%016llx set=%u binding=%u mask=0x%X var=%u",
                            (unsigned long long)hash_spv(
                                fs_cache->spv,
                                fs_cache->words),
                            fm.proj_set,
                            fm.proj_binding,
                            fm.proj_member_mask,
                            fm.proj_var);
                    }
                }
                free_spv_provenance(&fm);
            }
            if (stereo_skip_shader_patch(spv_hash))
            {
                STEREO_LOG(
                    "MESH_PATCH_SKIPPED p=%u hash=%016llx reason=skip_list",
                    p,
                    (unsigned long long)spv_hash);
                continue;
            }
            STEREO_LOG(
                "FS_PATCH_BEGIN hash=%016llx pipe=%u",
                (unsigned long long)spv_hash,
                p);
            STEREO_LOG("FS_ATTEMPT p=%u hash=%016llx quad=%u vs_fullscreen=%u gpl_flags=%u module=%p",(unsigned)p,(unsigned long long)spv_hash,is_quad,vs_fullscreen,gpl_flags,(void *)ci->pStages[fs_s].module);
            bool fs_patched = spirv_patch_stereo_fs(
                fs_cache->spv,
                fs_cache->words,
                &patched,
                &pc2);
            STEREO_LOG("FS_ATTEMPT_RESULT p=%u ok=%u",(unsigned)p,fs_patched);
            STEREO_LOG("FS_PATCH_RESULT hash=%016llx result=%u words=%zu",
                (unsigned long long)spv_hash,fs_patched ? 1 : 0,pc2);
            if (!fs_patched)
            {
                STEREO_LOG(
                    "Pipe %u: FS patch skipped — falling through to VS",
                    p);
            }
            else
            {
            STEREO_LOG("FS_PATCH_INSTALL p=%u old_module=%p patched_words=%zu",p,(void *)ci->pStages[fs_s].module,pc2);
            STEREO_LOG(
                "FS_PATCH_DONE hash=%016llx",
                (unsigned long long)spv_hash);
            STEREO_LOG(
                "spirv_patch_stereo_fs returned=%u patchedWords=%zu",
                patched ? 1 : 0,
                pc2);
            STEREO_LOG(
                "FS_PATCH_RETURN ptr=%p words=%zu hash=%016llx",
                (void *)patched,
                pc2,
                (unsigned long long)hash_spv(
                    patched,
                    pc2));
            STEREO_LOG(
                "FS_DUMP words=%zu ptr=%p hash=%016llx",
                pc2,
                (void *)patched,
                (unsigned long long)hash_spv(
                    patched,
                    pc2));
            if (dump) {
                char dp[512];
                _snprintf(
                    dp,
                    sizeof(dp)-1,
                    "%s\\%016llx+fs.spv",
                    dump,
                    (unsigned long long)spv_hash);
                FILE *f=fopen(dp,"wb");
                if (f) {
                    fwrite(patched,4,pc2,f);
                    fclose(f);
                }
            }
            VkShaderModuleCreateInfo smci={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                NULL,0,pc2*4,patched};
            VkShaderModule tmp=VK_NULL_HANDLE;
            VkResult mr=sd->real.CreateShaderModule(sd->real_device,&smci,NULL,&tmp);
            STEREO_LOG("FS_CREATE_MODULE_RESULT p=%u hash=%016llx result=%d module=%p words=%zu",p,(unsigned long long)spv_hash,mr,(void*)tmp,pc2);
            spirv_patched_free(patched);
            if (mr!=VK_SUCCESS) {
                STEREO_ERR("Pipe %u: quad FS module err %d",p,mr); continue; }
            uint32_t sc2=ci->stageCount;
            VkPipelineShaderStageCreateInfo *st=malloc(sc2*sizeof(*st));
            if (!st) { sd->real.DestroyShaderModule(sd->real_device,tmp,NULL); continue; }
            memcpy(st,ci->pStages,sc2*sizeof(*st));
            st[fs_s].module = tmp;
            if (stereo_stage_inline_spv(&st[fs_s]))
            st[fs_s].pNext = NULL;
            infos[p].pStages = st;
            STEREO_LOG("FS_PATCH_MODULE_CREATED p=%u module=%p",p,(void *)tmp);
            tmp_fs_mod[p] = tmp;
            tst[p] = st;
            infos[p].renderPass = pipeline_rp;
            STEREO_LOG("FS_STAGE_INSTALL p=%u fs_s=%u orig=%p patched=%p infos_stages=%u infos_pStages=%p st=%p",(unsigned)p,fs_s,(void*)ci->pStages[fs_s].module,(void*)infos[p].pStages[fs_s].module,infos[p].stageCount,(void*)infos[p].pStages,(void*)st);
            STEREO_LOG(
                "PATCHED_STAGE PathFS p=%u stage=%u orig=%p patched=%p pipeline_rp=%p",
                p,
                fs_s,
                (void *)ci->pStages[fs_s].module,
                (void *)tmp,
                (void*)pipeline_rp);
            STEREO_LOG(
                "Pipe %u: Path FS — quad sampler2DArray patch (%u stages)",
                p,
                sc2);
            STEREO_LOG(
                "SHADER_PATH_FS p=%u patched_fs=1 has_vs=%u vs_stage=%u",
                p,
                (unsigned)has_vs,
                vs_stage);
            }
        }
        if (in_mv_rp &&
            has_ms &&
            ms_stage != ~0u) {
            VkShaderModule ms_module =
                ci->pStages[ms_stage].module;
                STEREO_LOG(
                    "MESH_GATE p=%u in_mv=%u has_ms=%u ms_stage=%u module=%p",
                    p,
                    (unsigned)in_mv_rp,
                    (unsigned)has_ms,
                    ms_stage,
                    (void*)ms_module);
                StereoShaderCache *e =
                cache_find(sd, ms_module);
                if (!e) {
                    STEREO_LOG(
                        "MESH_CACHE_MISS p=%u module=%p cache_count=%u",
                        p,
                        (void*)ms_module,
                        (unsigned)sd->shader_cache_count);
                    for (uint32_t k = 0; k < sd->shader_cache_count; ++k) {
                        STEREO_LOG(
                            "MESH_CACHE[%u] module=%p hash=%016llx words=%zu exec=%d",
                            k,
                            (void*)sd->shader_cache[k].handle,
                            (unsigned long long)hash_spv(
                                sd->shader_cache[k].spv,
                                sd->shader_cache[k].words),
                            sd->shader_cache[k].words,
                            sd->shader_cache[k].exec_model);
                    }
                    continue;
                }
                if (e) {
                    size_t scan_i = 5;
                    while (scan_i < e->words) {
                        uint32_t iw = e->spv[scan_i] >> 16;
                        uint32_t io = e->spv[scan_i] & 0xffff;
                        if (!iw || scan_i + iw > e->words)
                            break;
                        if (io == SpvOpEntryPoint && iw >= 3) {
                            STEREO_LOG(
                                "MESH_ENTRYPOINT p=%u exec_model=%u function=%u",
                                p,
                                e->spv[scan_i + 1],
                                e->spv[scan_i + 2]);
                        }
                        scan_i += iw;
                    }
                }
                uint64_t spv_hash = hash_spv(e->spv, e->words);
                STEREO_LOG(
                    "MESH_PATH p=%u hash=%016llx words=%zu module=%p exec=%d",
                    p,
                    (unsigned long long)spv_hash,
                    e->words,
                    (void*)ms_module,
                    e->exec_model);
            if (dump)
            {
                char dp[512];
                _snprintf(
                    dp,
                    sizeof(dp)-1,
                    "%s\\%016llx-ms.spv",
                    dump,
                    (unsigned long long)spv_hash);
                FILE *f = fopen(dp, "rb");
                if (!f)
                {
                    f = fopen(dp, "wb");
                    if (f)
                    {
                        fwrite(e->spv, 4, e->words, f);
                        fclose(f);
                    }
                }
                else
                {
                    fclose(f);
                }
            }
            uint32_t *patched = NULL;
            size_t pc2 = 0;
            StereoDebugCtx *dbgM = &dbg_out[p];
            *dbgM = (StereoDebugCtx){
                .pipeline_index = p,
                .render_pass = ci->renderPass,
                .is_multiview = in_mv_rp,
                .stage = (uint32_t)VK_SHADER_STAGE_MESH_BIT_EXT,
                .proj_set = UINT32_MAX,
                .proj_binding = UINT32_MAX,
                .proj_member_mask = UINT32_MAX,
                .proj_var = UINT32_MAX
            };
            if (stereo_skip_shader_patch(spv_hash))
            {
                STEREO_LOG(
                    "MESH_PATCH_SKIPPED p=%u hash=%016llx reason=skip_list",
                    p,
                    (unsigned long long)spv_hash);
                continue;
            }
            if (!spirv_patch_stereo_mesh(
                &sd->stereo,
                e->spv,
                e->words,
                &patched,
                &pc2,
                lo,
                ro,
                conv,
                true,
                dbgM))
            {
                if (dump && patched && pc2)
                {
                    char dp[512];
                    _snprintf(
                        dp,
                        sizeof(dp)-1,
                        "%s\\%016llx-ms_failed.spv",
                        dump,
                        (unsigned long long)spv_hash);
                    FILE *f = fopen(dp, "wb");
                    if (f)
                    {
                        fwrite(patched, 4, pc2, f);
                        fclose(f);
                    }
                }
                continue;
            }
            if (dump)
            {
                char dp[512];
                _snprintf(
                    dp,
                    sizeof(dp)-1,
                    "%s\\%016llx+ms.spv",
                    dump,
                    (unsigned long long)spv_hash);
                FILE *f = fopen(dp, "wb");
                if (f)
                {
                    fwrite(patched, 4, pc2, f);
                    fclose(f);
                }
            }
            VkShaderModuleCreateInfo smci = {
                VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                NULL,
                0,
                pc2 * 4,
                patched
            };
            VkShaderModule tmp = VK_NULL_HANDLE;
            VkResult mr = sd->real.CreateShaderModule(
                sd->real_device,
                &smci,
                NULL,
                &tmp);
            spirv_patched_free(patched);
            if (mr != VK_SUCCESS)
            {
                STEREO_ERR(
                    "Pipe %u Mesh: module err %d",
                    p,
                    mr);
                continue;
            }
            uint32_t sc = ci->stageCount;
            VkPipelineShaderStageCreateInfo *st =
                malloc(sc * sizeof(*st));
            if (!st)
            {
                sd->real.DestroyShaderModule(
                    sd->real_device,
                    tmp,
                    NULL);
                continue;
            }
            memcpy(st, ci->pStages, sc * sizeof(*st));
            st[ms_stage].module = tmp;
            infos[p].pStages = st;
            tmp_mod[p] = tmp;
            tst[p] = st;
            infos[p].renderPass = pipeline_rp;
            STEREO_LOG(
                "SHADER_PATH_FINAL p=%u path=MS patched_ms=1 ms_stage=%u",
                p,
                ms_stage);
            continue;
        }
        if (has_gs && gs_stage != ~0u) {
            StereoShaderCache *e =
            cache_find(sd, ci->pStages[gs_stage].module);
            if (!e) {
                continue;
            }
            uint64_t spv_hash = hash_spv(e->spv, e->words);
            if (dump)
            {
                char dp[512];
                _snprintf(
                    dp,
                    sizeof(dp)-1,
                    "%s\\%016llx-gs.spv",
                    dump,
                    (unsigned long long)spv_hash);
                FILE *f = fopen(dp, "rb");
                if (!f)
                {
                    f = fopen(dp, "wb");
                    if (f)
                    {
                        fwrite(e->spv, 4, e->words, f);
                        fclose(f);
                    }
                }
                else
                {
                    fclose(f);
                }
            }
            uint32_t *patched = NULL;
            size_t pc2 = 0;
            StereoDebugCtx *dbgG = &dbg_out[p];
            *dbgG = (StereoDebugCtx){
                .pipeline_index = p,
                .render_pass = ci->renderPass,
                .is_multiview = in_mv_rp,
                .stage = (uint32_t)VK_SHADER_STAGE_GEOMETRY_BIT,
                .proj_set = UINT32_MAX,
                .proj_binding = UINT32_MAX,
                .proj_member_mask = UINT32_MAX,
                .proj_var = UINT32_MAX
            };
            uint32_t disabled_emit_count = 0;
            bool shader_disabled = stereo_shader_is_disabled(spv_hash);
            if (shader_disabled)
            {
                if (!stereo_disable_geometry_shader_spv(e->spv,e->words,&patched,&pc2,&disabled_emit_count))
                {
                    STEREO_LOG("SHADER_DISABLE_FAILED stage=geometry hash=%016llx",(unsigned long long)spv_hash);
                    continue;
                }
                STEREO_LOG("SHADER_DISABLED stage=geometry hash=%016llx emits=%u words=%zu",(unsigned long long)spv_hash,disabled_emit_count,pc2);
            }
            else if (!spirv_patch_stereo_vertex(
                &sd->stereo,
                e->spv, e->words,
                &patched, &pc2,
                lo, ro, conv,
                true,
                false,
                false,
                dbgG))
            {
                STEREO_LOG(
                    "Pipe %u PathGS: GS patch failed hash=%016llx",
                    p,
                    (unsigned long long)spv_hash);
                continue;
            }
            if (dump) {
                char dp[512];
                _snprintf(
                    dp,
                    sizeof(dp)-1,
                    "%s\\%016llx%s.spv",
                    dump,
                    (unsigned long long)spv_hash,
                    shader_disabled ? "-disabled-gs" : "+gs");
                FILE *f=fopen(dp,"wb");
                if (f) {
                    fwrite(patched,4,pc2,f);
                    fclose(f);
                }
            }
            VkShaderModuleCreateInfo smci={
                VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                NULL,0,pc2*4,patched};
                VkShaderModule tmp=VK_NULL_HANDLE;
                VkResult mr=sd->real.CreateShaderModule(
                    sd->real_device,&smci,NULL,&tmp);
                spirv_patched_free(patched);
                if (mr!=VK_SUCCESS) {
                    STEREO_ERR(
                        "Pipe %u PathGS: module err %d",
                        p,mr);
                    continue;
                }
                uint32_t sc=ci->stageCount;
                VkPipelineShaderStageCreateInfo *st=
                malloc(sc*sizeof(*st));
                if (!st) {
                    sd->real.DestroyShaderModule(
                        sd->real_device,tmp,NULL);
                    continue;
                }
                memcpy(st,ci->pStages,sc*sizeof(*st));
                st[gs_stage].module = tmp;
                infos[p].pStages = st;
                tmp_mod[p] = tmp;
                STEREO_LOG("PIPE_GS_MODULE p=%u disabled=%u original=%p patched=%p hash=%016llx words=%zu",p,shader_disabled,(void*)ci->pStages[gs_stage].module,(void*)tmp,(unsigned long long)spv_hash,e->words);
                tst[p] = st;
                infos[p].renderPass = pipeline_rp;
                STEREO_LOG(
                    "SHADER_PATH_FINAL p=%u path=GS patched_gs=1 gs_stage=%u",
                    p,
                    gs_stage);
                continue;
            }
        /* ── Path A: patch existing TES ──────────────────────────────── */
        if (has_tes && tes_stage!=~0u) {
            StereoShaderCache *e=cache_find(sd, ci->pStages[tes_stage].module);
            if (!e) { STEREO_LOG("Pipe %u PathA: TES not cached",p); continue; }
            STEREO_LOG(
                "SHADER_MODULE stage=TES hash=%016llx words=%zu module=%p",
                (unsigned long long)hash_spv(e->spv, e->words),
                e->words,
                (void*)ci->pStages[tes_stage].module);
            if (dump)
            {
                uint64_t spv_hash=hash_spv(e->spv, e->words);
                char dp[512];
                _snprintf(
                    dp,
                    sizeof(dp)-1,
                    "%s\\%016llx-ts.spv",
                    dump,
                    (unsigned long long)spv_hash);
                FILE *f = fopen(dp, "rb");
                if (!f)
                {
                    f = fopen(dp, "wb");
                    if (f)
                    {
                        fwrite(
                            e->spv,
                            4,
                            e->words,
                            f);
                        fclose(f);
                    }
                }
                else
                {
                    fclose(f);
                }
            }
            uint32_t *patched=NULL; size_t pc2=0;
            STEREO_LOG(
                "[CALL A] lo=%f ro=%f conv=%f flip=%d",
                lo,
                ro,
                conv,
                sd->stereo.flip_eyes);
                StereoDebugCtx dbgA = {
                    p,
                    ci->renderPass,
                    in_mv_rp,
                    (uint32_t)VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                    0,
                    0
                };
                if (!spirv_patch_stereo_vertex(
                        &sd->stereo,
                        e->spv, e->words,
                        &patched, &pc2,
                        lo, ro, conv,
                        true,
                        false,
                        false,
                        &dbgA))
                {
                STEREO_LOG("TES patch failed");
                if (dump && patched && pc2) {
                    uint64_t spv_hash = hash_spv(e->spv, e->words);
                    char dp[512];
                    _snprintf(
                        dp,
                        sizeof(dp)-1,
                        "%s\\%016llx-ts_failed.spv",
                        dump,
                        (unsigned long long)spv_hash);
                    FILE *f=fopen(dp,"wb");
                    if (f) {
                        fwrite(patched,4,pc2,f);
                        fclose(f);
                    }
                }
                STEREO_LOG("Pipe %u PathA: patch failed",p);
                continue;
            }
            if (dump) {
                uint64_t spv_hash = hash_spv(e->spv, e->words);
                char dp[512];
                _snprintf(
                    dp,
                    sizeof(dp)-1,
                    "%s\\%016llx+ts.spv",
                    dump,
                    (unsigned long long)spv_hash);
                FILE *f=fopen(dp,"wb");
                if (f) {
                    fwrite(patched,4,pc2,f);
                    fclose(f);
                }
            }
            VkShaderModuleCreateInfo smci={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                NULL,0,pc2*4,patched};
            VkShaderModule tmp=VK_NULL_HANDLE;
            VkResult mr=sd->real.CreateShaderModule(sd->real_device,&smci,NULL,&tmp);
            spirv_patched_free(patched);
            if (mr!=VK_SUCCESS) {
                STEREO_ERR("Pipe %u PathA: module err %d",p,mr); continue; }
            uint32_t sc=ci->stageCount;
            VkPipelineShaderStageCreateInfo *st=malloc(sc*sizeof(*st));
            if (!st) { sd->real.DestroyShaderModule(sd->real_device,tmp,NULL); continue; }
            memcpy(st,ci->pStages,sc*sizeof(*st));
            st[tes_stage].module = tmp;
            infos[p].pStages = st;
            tmp_mod[p] = tmp;
            tst[p] = st;
            infos[p].renderPass = pipeline_rp;
            STEREO_LOG(
                "PATCHED_STAGE PathA p=%u stage=%u orig=%p patched=%p pipeline_rp=%p",
                p,
                tes_stage,
                (void *)ci->pStages[tes_stage].module,
                (void *)tmp,
                (void *)pipeline_rp);
            STEREO_LOG(
                "Pipe %u: Path A — TES patched (gl_ViewIndex)",
                p);
            STEREO_LOG(
                "SHADER_PATH_FINAL p=%u path=TES patched_tes=1 tes_stage=%u",
                p,
                tes_stage);
            continue;
        }
        STEREO_LOG(
        "PATHB_GATE p=%u gpl=0x%x eligible=%u in_mv=%u quad=%u has_vs=%u vs_stage=%u has_tcs=%u has_tes=%u has_gs=%u has_ms=%u has_fs=%u",
        p,
        gpl_flags,
        (unsigned)(in_mv_rp &&
            ci->stageCount > 0 &&
            has_vs &&
            !has_tcs &&
            vs_stage != ~0u),
        (unsigned)in_mv_rp,
        (unsigned)is_quad,
        (unsigned)has_vs,
        vs_stage,
        (unsigned)has_tcs,
        (unsigned)has_tes,
        (unsigned)has_gs,
        (unsigned)has_ms,
        (unsigned)has_fs);
        /* ── Path B: patch VS with gl_ViewIndex ──────────────────────────
         * Only patch actual multiview render passes.
         * Non-multiview passes include deferred G-buffer, shadow, SSAO,
         * and post-processing passes that must remain center-eye.
         */
        if (in_mv_rp &&
            ci->stageCount > 0 &&
            has_vs &&
            !has_tcs &&
            vs_stage != ~0u &&
            !disabled_vs[p] &&
            !vs_pure_quad &&
            !(sd->stereo.mono_fullscreen_quad && (vs_quad_fs || vs_matrix_quad) && !(force_sky_depth)))
        {
            StereoShaderCache inline_e;
            StereoShaderCache *e=cache_find(sd, ci->pStages[vs_stage].module);
            const VkShaderModuleCreateInfo *inline_smci=stereo_stage_inline_spv(&ci->pStages[vs_stage]);
            if (!e && inline_smci && inline_smci->pCode && inline_smci->codeSize >= 4)
            {
                inline_e.spv=(uint32_t *)inline_smci->pCode;
                inline_e.words=inline_smci->codeSize/4;
                e=&inline_e;
                STEREO_LOG("INLINE_VS PathB p=%u codeSize=%zu words=%zu hash=%016llx",p,inline_smci->codeSize,e->words,(unsigned long long)hash_spv(e->spv,e->words));
            }
            if (!e) { STEREO_LOG("Pipe %u PathB: VS not cached",p); continue; }
            STEREO_LOG(
                "SHADER_MODULE stage=VS hash=%016llx words=%zu module=%p",
                (unsigned long long)hash_spv(e->spv, e->words),
                e->words,
                (void*)ci->pStages[vs_stage].module);
            STEREO_LOG(
                "VS_PIPE_STATE hash=%016llx topology=%u cull=%u front=%u depth_test=%u depth_write=%u depth_compare=%u",
                (unsigned long long)hash_spv(e->spv, e->words),
                ci->pInputAssemblyState ? ci->pInputAssemblyState->topology : UINT32_MAX,
                ci->pRasterizationState ? ci->pRasterizationState->cullMode : UINT32_MAX,
                ci->pRasterizationState ? ci->pRasterizationState->frontFace : UINT32_MAX,
                ci->pDepthStencilState ? ci->pDepthStencilState->depthTestEnable : UINT32_MAX,
                ci->pDepthStencilState ? ci->pDepthStencilState->depthWriteEnable : UINT32_MAX,
                ci->pDepthStencilState ? ci->pDepthStencilState->depthCompareOp : UINT32_MAX);
            STEREO_LOG(
                "VS_CONTEXT hash=%016llx rp=%p mv=%d color=%p depth=%d",
                (unsigned long long)hash_spv(e->spv, e->words),
                (void*)ci->renderPass,
                in_mv_rp,
                (void*)ci->renderPass,
                (ci->pDepthStencilState != NULL));
            if (dump)
            {
                uint64_t spv_hash=hash_spv(e->spv, e->words);
                char dp[512];
                _snprintf(
                    dp,
                    sizeof(dp)-1,
                    "%s\\%016llx-vs.spv",
                    dump,
                    (unsigned long long)spv_hash);
                FILE *f = fopen(dp, "rb");
                if (!f)
                {
                    f = fopen(dp, "wb");
                    if (f)
                    {
                        fwrite(
                            e->spv,
                            4,
                            e->words,
                            f);
                        fclose(f);
                    }
                }
                else
                {
                    fclose(f);
                }
            }
            uint32_t *patched=NULL; size_t pc2=0;
            STEREO_LOG(
                "[CALL B] lo=%f ro=%f conv=%f flip=%d",
                lo,
                ro,
                conv,
                sd->stereo.flip_eyes);
            STEREO_LOG(
                "PATCH_CONSTS lo=%f ro=%f conv=%f",
                lo,
                ro,
                conv);
            STEREO_LOG(
                "[CALL B] multiview=%d pass_exists=%d",
                sd->stereo.multiview,
                sd->multiview_pass_exists);
            STEREO_LOG(
                "PathB candidate module=%p words=%zu",
                (void*)ci->pStages[vs_stage].module,
                e->words);
            StereoDebugCtx *dbgB = &dbg_out[p];
            *dbgB = (StereoDebugCtx){
                .pipeline_index = p,
                .render_pass = ci->renderPass,
                .is_multiview = in_mv_rp,
                .stage = (uint32_t)VK_SHADER_STAGE_VERTEX_BIT,
                .vertex_binding_count = ci->pVertexInputState ? ci->pVertexInputState->vertexBindingDescriptionCount : 0,
                .is_quad = 9,
                .proj_set = UINT32_MAX,
                .proj_binding = UINT32_MAX,
                .proj_member_mask = UINT32_MAX,
                .proj_var = UINT32_MAX,
                .has_dynamic_rendering = has_dynamic_rendering,
                .color_attachment_count = dynamic_color_count,
                .color_attachment0_format = dynamic_color_count ? dynamic_color0 : VK_FORMAT_UNDEFINED,
                .depth_attachment_format = dynamic_depth,
                .depth_test_enable = ci->pDepthStencilState ? ci->pDepthStencilState->depthTestEnable : VK_FALSE,
                .depth_write_enable = ci->pDepthStencilState ? ci->pDepthStencilState->depthWriteEnable : VK_FALSE,
                .topology = ci->pInputAssemblyState ? ci->pInputAssemblyState->topology : VK_PRIMITIVE_TOPOLOGY_MAX_ENUM
            };
            if (sd->stereo.mono_fullscreen_quad && procedural_quad_pipeline)
            {
                STEREO_LOG("PROCEDURAL_QUAD_VS_SKIP p=%u procedural=%u color=%u depth=%u blend=%u",p,vs_procedural_index_quad,dynamic_color0,dynamic_depth,ci->pColorBlendState->pAttachments[0].blendEnable);
                continue;
            }
            STEREO_LOG("VS_SKY_CLASS hash=%016llx background=%u procedural=%u flatten=%u quad_fs=%u matrix=%u uv_quad=%u",
                (unsigned long long)hash_spv(e->spv, e->words),
                vs_background,
                procedural_sky,
                flatten_sky,
                vs_quad_fs,
                vs_procedural_sky && !vs_quad_fs,
                vs_uv_quad);
            if (vs_uv_quad)
            {
                STEREO_LOG("PATHB_SKIP_UV_QUAD hash=%016llx",
                    (unsigned long long)hash_spv(e->spv, e->words));
                continue;
            }
            bool mono_shadow_fs_signature=false;
            StereoShaderCache fs_gate_tmp;
            if(has_fs&&fs_stage!=~0u)
            {
                StereoShaderCache *fg=stereo_stage_spv(sd,&ci->pStages[fs_stage],&fs_gate_tmp);
                if(fg)
                {
                    bool fs_vec3_input=false;
                    bool fs_direct_sample_store=false;
                    uint32_t fs_sample_id=0;
                    uint32_t fs_sample_count=0;
                    uint32_t fs_float_arithmetic=0;
                    for(size_t fi=5;fi<fg->words;)
                    {
                        uint32_t fw=fg->spv[fi]>>16;
                        uint32_t fo=fg->spv[fi]&0xffff;
                        if(!fw||fi+fw>fg->words)break;
                        if(fo==SpvOpVariable&&fw>=4&&fg->spv[fi+3]==SpvStorageClassInput)
                        {
                            uint32_t pointer_id=fg->spv[fi+1];
                            uint32_t pointee_id=0;
                            for(size_t pi=5;pi<fg->words;)
                            {
                                uint32_t pw=fg->spv[pi]>>16;
                                uint32_t po=fg->spv[pi]&0xffff;
                                if(!pw||pi+pw>fg->words)break;
                                if(po==SpvOpTypePointer&&pw>=4&&fg->spv[pi+1]==pointer_id&&fg->spv[pi+2]==SpvStorageClassInput)
                                {
                                    pointee_id=fg->spv[pi+3];
                                    break;
                                }
                                pi+=pw;
                            }
                            for(size_t vi=5;vi<fg->words&&pointee_id;)
                            {
                                uint32_t vw=fg->spv[vi]>>16;
                                uint32_t vo=fg->spv[vi]&0xffff;
                                if(!vw||vi+vw>fg->words)break;
                                if(vo==SpvOpTypeVector&&vw>=4&&fg->spv[vi+1]==pointee_id&&fg->spv[vi+3]==3)
                                {
                                    fs_vec3_input=true;
                                    break;
                                }
                                vi+=vw;
                            }
                        }
                        if(fo==SpvOpImageSampleImplicitLod&&fw>=4)
                        {
                            fs_sample_count++;
                            fs_sample_id=fg->spv[fi+2];
                        }
                        if(fo==SpvOpStore&&fw>=3&&fg->spv[fi+2]==fs_sample_id&&fs_sample_id)
                            fs_direct_sample_store=true;
                        if(fo==SpvOpFAdd||fo==SpvOpFSub||fo==SpvOpFMul||fo==SpvOpFDiv)
                            fs_float_arithmetic++;
                        fi+=fw;
                    }
                    mono_shadow_fs_signature=fs_vec3_input&&fs_sample_count==1&&fs_direct_sample_store&&fs_float_arithmetic==0;
                }
            }
            bool mono_shadow_depth_only=has_dynamic_rendering&&dynamic_color_count==0&&dynamic_depth!=VK_FORMAT_UNDEFINED&&ci->pDepthStencilState&&!ci->pDepthStencilState->depthTestEnable&&!ci->pDepthStencilState->depthWriteEnable;
            bool mono_shadow_texture_candidate=sd->stereo.mono_shadow&&in_mv_rp&&!has_gs&&!has_tes&&!has_tcs&&!has_ms&&mono_shadow_depth_only&&mono_shadow_fs_signature;
            if(sd->stereo.mono_shadow)
                STEREO_LOG("MONO_SHADOW_TEXTURE_GATE candidate=%u vs=%016llx fs_signature=%u depth_only=%u color_count=%u depth_format=%u depth_test=%u depth_write=%u",(unsigned)mono_shadow_texture_candidate,(unsigned long long)hash_spv(e->spv,e->words),mono_shadow_fs_signature,mono_shadow_depth_only,dynamic_color_count,dynamic_depth,ci->pDepthStencilState?ci->pDepthStencilState->depthTestEnable:0,ci->pDepthStencilState?ci->pDepthStencilState->depthWriteEnable:0);
            if(mono_shadow_texture_candidate)
            {
                STEREO_LOG("PIPE_SHADOW_TEXTURE_SKIP p=%u vs=%016llx reason=depth_only_sample_passthrough",(unsigned)p,(unsigned long long)hash_spv(e->spv,e->words));
                continue;
            }
            if (!spirv_patch_stereo_vertex(
                    &sd->stereo,
                    e->spv, e->words,
                    &patched, &pc2,
                    lo, ro, conv,
                    /*inj_vi=*/true,
                    force_sky_depth,
                    procedural_sky,
                    dbgB)) {
                STEREO_LOG("PATHB_RESULT p=%u hash=%016llx PATCH_FAILED",p,(unsigned long long)hash_spv(e->spv, e->words));
                continue;
            }
            STEREO_LOG(
                "PATHB_RESULT p=%u orig_hash=%016llx orig_words=%zu patched_hash=%016llx patched_words=%zu",
                p,
                (unsigned long long)hash_spv(e->spv, e->words),
                e->words,
                (unsigned long long)hash_spv(patched, pc2),
                pc2);
            if (dump) {
                uint64_t spv_hash = hash_spv(e->spv, e->words);
                char dp[512];
                _snprintf(
                    dp,
                    sizeof(dp)-1,
                    "%s\\%016llx+vs.spv",
                    dump,
                    (unsigned long long)spv_hash);
                FILE *f=fopen(dp,"wb");
                if (f) {
                    fwrite(patched,4,pc2,f);
                    fclose(f);
                }
            }
            VkShaderModuleCreateInfo smci={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                NULL,0,pc2*4,patched};
            VkShaderModule tmp=VK_NULL_HANDLE;
            VkResult mr=sd->real.CreateShaderModule(sd->real_device,&smci,NULL,&tmp);
            spirv_patched_free(patched);
            if (mr!=VK_SUCCESS) {
                STEREO_ERR("Pipe %u PathB: VS module err %d",p,mr); continue; }
            uint32_t sc=ci->stageCount;
            VkPipelineShaderStageCreateInfo *st=tst[p];
            if (!st) {
            st=malloc(sc*sizeof(*st));
            if (!st) { sd->real.DestroyShaderModule(sd->real_device,tmp,NULL); continue; }
            memcpy(st,ci->pStages,sc*sizeof(*st));
            }
            st[vs_stage].module = tmp;
            if (stereo_stage_inline_spv(&st[vs_stage]))
            st[vs_stage].pNext = NULL;
            infos[p].pStages = st;
            tmp_mod[p] = tmp;
            tst[p] = st;
            infos[p].renderPass = pipeline_rp;
            STEREO_LOG(
                "PATCHED_STAGE PathB p=%u stage=%u orig=%p patched=%p pipeline_rp=%p",
                p,
                vs_stage,
                (void *)ci->pStages[vs_stage].module,
                (void *)tmp,
                (void *)pipeline_rp);
            STEREO_LOG(
                "Pipe %u: Path B — VS gl_ViewIndex patch",
                p);
            STEREO_LOG(
                "SHADER_PATH_FINAL p=%u path=VS patched_vs=1 vs_stage=%u",
                p,
                vs_stage);
            continue;
        }
        STEREO_LOG("Pipe %u: no patchable VS/TES stage (stageCount=%u has_vs=%d has_tes=%d has_tcs=%d) — not patched",
                   p, ci->stageCount, has_vs, has_tes, has_tcs);
        STEREO_LOG(
            "SHADER_PATH_FINAL p=%u path=NONE has_vs=%u has_fs=%u quad=%u fs_result=%u vs_result=%u",
            p,has_vs,has_fs,is_quad,has_fs ? 1 : 0,has_vs ? 1 : 0);
    }
    PIPE_DECISION_CONTINUE:
    /* ── PATCH 5: RenderPass-based multiview binding ─────────────── */
    for (uint32_t p = 0; p < N; p++) {
        StereoRenderPassInfo *rpi = NULL;
        VkRenderPass pipeline_rp = pCI[p].renderPass;
        if (pCI[p].renderPass != VK_NULL_HANDLE)
            rpi = stereo_rp_lookup(sd, pCI[p].renderPass);
        STEREO_LOG(
            "PIPE_RP p=%u ci_rp=%p rpi=%p has_mv=%u view_mask=0x%X mv=%p",
            p,
            (void*)pCI[p].renderPass,
            (void*)rpi,
            rpi ? (unsigned)rpi->has_multiview : 0,
            rpi ? rpi->view_mask : 0,
            rpi ? (void*)rpi->mv_handle : NULL);
        if (rpi &&
            rpi->has_multiview &&
            rpi->mv_handle != VK_NULL_HANDLE)
        {
            pipeline_rp = rpi->mv_handle;
            STEREO_LOG(
                "PIPE_MV_RP_FINAL p=%u original=%p pipeline_rp=%p",
                p,
                (void*)pCI[p].renderPass,
                (void*)pipeline_rp);
        }
        bool pipeline_patched =
            tst[p] != NULL;
        STEREO_LOG(
            "PIPE_RP_STEREO p=%u patched=%u tmp=%p pipeline_rp=%p",
            p,
            (unsigned)pipeline_patched,
            (void*)tmp_mod[p],
            (void*)pipeline_rp);
        if (pipeline_rp != pCI[p].renderPass)
            infos[p].renderPass = pipeline_rp;
        else
            infos[p].renderPass = pCI[p].renderPass;
    }
    for (uint32_t p = 0; p < N; p++) {
        VkPipelineCreateFlags2CreateInfoKHR *flags2_ci=NULL;
        VkGraphicsPipelineLibraryCreateInfoEXT *gpl_ci=NULL;
        VkPipelineLibraryCreateInfoKHR *lib_ci=NULL;
        for (const VkBaseInStructure *x=(const VkBaseInStructure *)pCI[p].pNext;x;x=x->pNext) {
            if (x->sType==VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT) gpl_ci=(VkGraphicsPipelineLibraryCreateInfoEXT *)x;
            if (x->sType==VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR) lib_ci=(VkPipelineLibraryCreateInfoKHR *)x;
            if (x->sType==VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR) flags2_ci=(VkPipelineCreateFlags2CreateInfoKHR *)x;
            STEREO_LOG("PIPE_PNEXT p=%u sType=%u ptr=%p next=%p",
                p,(unsigned)x->sType,(void *)x,(void *)x->pNext);
        }
        STEREO_LOG("PIPE_GPL p=%u flags=0x%llx gpl=0x%x libs=%u flags2=%u",(unsigned)p,(unsigned long long)pCI[p].flags,gpl_ci?(unsigned)gpl_ci->flags:0,lib_ci?(unsigned)lib_ci->libraryCount:0,flags2_ci?1:0);
        STEREO_LOG(
            "PIPE_FINAL p=%u ci_rp=%p final_rp=%p stages=%u",
            p,
            (void*)pCI[p].renderPass,
            (void*)infos[p].renderPass,
            infos[p].stageCount);
    }
    for (uint32_t p = 0; p < N; ++p)
    {
        STEREO_LOG(
            "PIPE_CREATE pipeline=%u renderPass=%p subpass=%u",
            p,
            infos[p].renderPass,
            infos[p].subpass);
        for (uint32_t s = 0; s < infos[p].stageCount; s++)
        {
            const VkPipelineShaderStageCreateInfo *pst=&infos[p].pStages[s];
            STEREO_LOG("PIPE_STAGE_RAW p=%u stage=%u ptr=%p sType=%u pNext=%p module=%p flags=0x%x name=%s",
                p,s,(void *)pst,(unsigned)pst->sType,(void *)pst->pNext,(void *)pst->module,
                (unsigned)pst->flags,pst->pName ? pst->pName : "(null)");
            const VkBaseInStructure *sx=(const VkBaseInStructure *)pst->pNext;
            uint32_t has_identifier=0;
            while (sx)
            {
                STEREO_LOG("PIPE_STAGE_PNEXT p=%u stage=%u sType=%u ptr=%p next=%p",
                    p,s,(unsigned)sx->sType,(void *)sx,(void *)sx->pNext);
                if (sx->sType==VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT)
                {
                    const VkPipelineShaderStageModuleIdentifierCreateInfoEXT *mi=(const VkPipelineShaderStageModuleIdentifierCreateInfoEXT *)sx;
                    has_identifier=1;
                    STEREO_LOG("PIPE_STAGE_IDENTIFIER p=%u stage=%u module=%p identifierSize=%u",
                        p,s,(void *)pst->module,mi->identifierSize);
                }
                sx=sx->pNext;
            }
            STEREO_LOG(
                "PIPE_STAGE p=%u stage=%u vkstage=0x%x module=%p patched_tmp=%u identifier=%u",
                p,
                s,
                pst->stage,
                (void *)pst->module,
                (unsigned)(
                    (pst->module == tmp_mod[p] && tmp_mod[p] != VK_NULL_HANDLE) ||
                    (pst->module == tmp_fs_mod[p] && tmp_fs_mod[p] != VK_NULL_HANDLE)),
                has_identifier);
        }
    }
    STEREO_LOG(
        "[PIPE BEFORE DRIVER] N=%u",
        N);
    for (uint32_t p = 0; p < N; ++p)
    {
        STEREO_LOG(
            "[PIPE %u] patched=%d tmp=%p stages=%u",
            p,
            tst[p] != NULL,
            (void*)tmp_mod[p],
            infos[p].stageCount);
        for (uint32_t s = 0; s < infos[p].stageCount; ++s)
        {
            const VkPipelineShaderStageCreateInfo *st =
                &infos[p].pStages[s];
            STEREO_LOG(
                "    stage=%u module=%p stageFlags=0x%x",
                s,
                (void*)st->module,
                st->stage);
        }
    }
    for (uint32_t dbg_p = 0; dbg_p < N; ++dbg_p) {
        STEREO_LOG(
            "[FINAL_PIPE %u] stages=%u patched=%u tmp=%p renderPass=%p",
            dbg_p,
            infos[dbg_p].stageCount,
            tst[dbg_p] != NULL,
            (void*)tmp_mod[dbg_p],
            (void*)infos[dbg_p].renderPass);
        for (uint32_t dbg_s = 0; dbg_s < infos[dbg_p].stageCount; ++dbg_s) {
            const VkPipelineShaderStageCreateInfo *dbg_st =
            &infos[dbg_p].pStages[dbg_s];
            STEREO_LOG(
                "[FINAL_STAGE %u:%u] stage=0x%x module=%p",
                dbg_p,
                dbg_s,
                dbg_st->stage,
                (void *)dbg_st->module);
        }
    }
    uint64_t *original_vs_hash = calloc(N, sizeof(*original_vs_hash));
    if (!original_vs_hash)
    {
        for (uint32_t p=0;p<N;p++)
        {
            if (tmp_mod[p])
                sd->real.DestroyShaderModule(sd->real_device,tmp_mod[p],NULL);
            if (tmp_fs_mod[p])
                sd->real.DestroyShaderModule(sd->real_device,tmp_fs_mod[p],NULL);
            free(tst[p]);
        }
        free(tmp_mod); free(tmp_fs_mod); free(tst); free(infos); free(disabled_raster); free(disabled_vs);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    for (uint32_t p=0;p<N;p++)
    {
        for (uint32_t s=0;s<pCI[p].stageCount;s++)
        {
            const VkPipelineShaderStageCreateInfo *st=&pCI[p].pStages[s];
            if (st->stage==VK_SHADER_STAGE_VERTEX_BIT)
            {
                StereoShaderCache *vs_cache=cache_find(sd,st->module);
                if (vs_cache)
                    original_vs_hash[p]=hash_spv(vs_cache->spv,vs_cache->words);
                break;
            }
        }
    }
    VkResult res=sd->real.CreateGraphicsPipelines(sd->real_device,pc,N,infos,pAlloc,pP);
    STEREO_LOG(
        "[PIPE AFTER DRIVER] res=%d",
        res);
    for (uint32_t p = 0; p < N; p++) {
        uint64_t created_gs_hash = 0;
        for (uint32_t s = 0; s < infos[p].stageCount; s++) {
            if (infos[p].pStages[s].stage == VK_SHADER_STAGE_GEOMETRY_BIT) {
                StereoShaderCache hash_tmp;
                StereoShaderCache *hash_sc = stereo_stage_spv(sd, &infos[p].pStages[s], &hash_tmp);
                if (hash_sc)
                    created_gs_hash = hash_spv(hash_sc->spv, hash_sc->words);
            }
        }
        STEREO_LOG(
            "PIPE_CREATED p=%u pipe=%p result=%d rp=%p orig_rp=%p stages=%u gs_hash=%016llx rasterizer_discard=%u",
            p,
            (res == VK_SUCCESS) ? (void*)pP[p] : NULL,
            res,
            (void*)infos[p].renderPass,
            (void*)pCI[p].renderPass,
            infos[p].stageCount,
            (unsigned long long)created_gs_hash,
            infos[p].pRasterizationState ? (unsigned)infos[p].pRasterizationState->rasterizerDiscardEnable : 0);
        if (res == VK_SUCCESS)
        {
            StereoPipelineInfo *info =
                add_pipeline_info(sd);
            if (info)
            {
                info->pipeline = pP[p];
                info->original_renderpass =
                    pCI[p].renderPass;
                info->mv_renderpass =
                    infos[p].renderPass;
                info->stage_count =
                    infos[p].stageCount;
                info->is_quad =
                    (!pCI[p].pVertexInputState ||
                     pCI[p].pVertexInputState->vertexBindingDescriptionCount == 0);
                
                info->vertex_binding_count =
                    pCI[p].pVertexInputState ?
                    pCI[p].pVertexInputState->vertexBindingDescriptionCount : 0;
                info->vs_hash = 0;
                info->depth_test_enable = pCI[p].pDepthStencilState ? pCI[p].pDepthStencilState->depthTestEnable : VK_FALSE;
                info->depth_write_enable = pCI[p].pDepthStencilState ? pCI[p].pDepthStencilState->depthWriteEnable : VK_FALSE;
                info->depth_compare_op = pCI[p].pDepthStencilState ? pCI[p].pDepthStencilState->depthCompareOp : VK_COMPARE_OP_ALWAYS;
                info->blend_enable = pCI[p].pColorBlendState && pCI[p].pColorBlendState->attachmentCount && pCI[p].pColorBlendState->pAttachments[0].blendEnable;
                info->view_mask = 0; /* default */
                info->has_proj_ubo          = dbg_out[p].has_proj_ubo;
                info->proj_set              = dbg_out[p].proj_set;
                info->proj_binding          = dbg_out[p].proj_binding;
                info->proj_member_mask      = dbg_out[p].proj_member_mask;
                info->proj_var              = dbg_out[p].proj_var;
                STEREO_LOG(
                    "PROJ_PIPE_INFO pipe=%p has=%u set=%u binding=%u member=%u var=%u",
                    (void *)info->pipeline,
                    info->has_proj_ubo,
                    info->proj_set,
                    info->proj_binding,
                    info->proj_member_mask,
                    info->proj_var);
                for (uint32_t s = 0; s < infos[p].stageCount; s++)
                {
                    const VkPipelineShaderStageCreateInfo *st =
                        &infos[p].pStages[s];
                    if (st->stage == VK_SHADER_STAGE_VERTEX_BIT)
                    {
                        info->vs_module = st->module;
                        info->patched_vs =
                            (tmp_mod[p] != VK_NULL_HANDLE &&
                             st->module == tmp_mod[p]);
                        info->vs_hash = original_vs_hash[p];
                    }
                    if (st->stage == VK_SHADER_STAGE_GEOMETRY_BIT)
                    {
                        info->gs_module = st->module;
                    }
                    if (st->stage == VK_SHADER_STAGE_MESH_BIT_EXT)
                    {
                        info->ms_module = st->module;
                        info->patched_ms =
                            (tmp_mod[p] != VK_NULL_HANDLE &&
                             st->module == tmp_mod[p]);
                    }
                    if (st->stage == VK_SHADER_STAGE_FRAGMENT_BIT)
                    {
                        info->fs_module = st->module;
                        info->patched_fs =
                            (tmp_fs_mod[p] != VK_NULL_HANDLE &&
                             st->module == tmp_fs_mod[p]);
                        /*
                         * Always probe the fragment shader too.
                         * VS/TES may already have filled proj info, but FS can carry
                         * its own projection UBO for SSAO / post-process paths.
                         */
                        StereoShaderCache *fs_cache = cache_find(sd, st->module);
                        if (fs_cache)
                        {
                            uint64_t h = hash_spv(fs_cache->spv, fs_cache->words);
                            STEREO_LOG(
                                "FS_PIPE_MODULE module=%p hash=%016llx words=%zu",
                                (void *)st->module,
                                (unsigned long long)h,
                                fs_cache->words);
                        }
                    }
                }
            }
            STEREO_LOG(
                "PIPE_INFO pipe=%p rp=%p orig_rp=%p stages=%u",
                (void*)pP[p],
                (void*)infos[p].renderPass,
                (void*)pCI[p].renderPass,
                infos[p].stageCount);
        }
    }
    STEREO_LOG(
        "PIPE_CREATE_END result=%d multiview_pass_exists=%d",
        res,
        sd->multiview_pass_exists);
    for (uint32_t p=0;p<N;p++) {
        if (tmp_mod[p]) {
            if (sd->tmp_module_count<MAX_TMP_MODULES)
                sd->tmp_modules[sd->tmp_module_count++]=tmp_mod[p];
            else
                sd->real.DestroyShaderModule(sd->real_device,tmp_mod[p],NULL);
        }
        if (tmp_fs_mod[p]) {
            if (sd->tmp_module_count<MAX_TMP_MODULES)
                sd->tmp_modules[sd->tmp_module_count++]=tmp_fs_mod[p];
            else
                sd->real.DestroyShaderModule(sd->real_device,tmp_fs_mod[p],NULL);
        }
        free(tst[p]);
    }
    free(original_vs_hash);
    free(tmp_mod); free(tmp_fs_mod); free(tst); free(infos); free(disabled_raster); free(disabled_vs);
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_CreateRayTracingPipelinesKHR(
    VkDevice device,
    VkDeferredOperationKHR deferredOperation,
    VkPipelineCache pipelineCache,
    uint32_t createInfoCount,
    const VkRayTracingPipelineCreateInfoKHR *pCreateInfos,
    const VkAllocationCallbacks *pAllocator,
    VkPipeline *pPipelines)
{
    STEREO_LOG(
        "RT_PIPE_CREATE_BEGIN count=%u infos=%p",
        createInfoCount,
        (void*)pCreateInfos);
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd)
        return VK_ERROR_DEVICE_LOST;
    if (!sd->real.CreateRayTracingPipelinesKHR)
    {
        STEREO_ERR("RT_PIPE_CREATE missing real dispatch");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkRayTracingPipelineCreateInfoKHR *patched_ci =
    calloc(createInfoCount, sizeof(*patched_ci));
    VkPipelineShaderStageCreateInfo **patched_stages =
    calloc(createInfoCount, sizeof(*patched_stages));
    VkShaderModule **tmp_raygen_modules =
    calloc(createInfoCount, sizeof(*tmp_raygen_modules));
    if (!patched_ci || !patched_stages || !tmp_raygen_modules)
    {
        free(patched_ci);
        free(patched_stages);
        free(tmp_raygen_modules);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    for (uint32_t p = 0; p < createInfoCount; p++)
    {
        const VkRayTracingPipelineCreateInfoKHR *ci = &pCreateInfos[p];
        patched_ci[p] = *ci;
        tmp_raygen_modules[p] = calloc(ci->stageCount, sizeof(*tmp_raygen_modules[p]));
        if (!tmp_raygen_modules[p])
        {
            for (uint32_t q = 0; q < p; q++) free(tmp_raygen_modules[q]);
            free(patched_ci);
            free(patched_stages);
            free(tmp_raygen_modules);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        for (uint32_t s = 0; s < ci->stageCount; s++)
        {
            const VkPipelineShaderStageCreateInfo *st = &ci->pStages[s];
            if (st->stage != VK_SHADER_STAGE_RAYGEN_BIT_KHR)
                continue;
            StereoShaderCache *cache = cache_find(sd, st->module);
            if (!cache)
            {
                STEREO_LOG(
                    "RT_PATCH_CACHE_MISS p=%u stage=%u module=%p",
                    p,
                    s,
                    (void *)st->module);
                continue;
            }
            STEREO_LOG(
                "RT_PATCH_ATTEMPT p=%u stage=%u module=%p words=%zu exec_model=%u",
                p,
                s,
                (void *)st->module,
                cache->words,
                cache->exec_model);
            const char *dump = stereo_getenv("VKS3D_DUMP_SPIRV");
            if (dump)
            {
                uint64_t spv_hash = hash_spv(cache->spv, cache->words);
                char dp[512];
                _snprintf(
                    dp,
                    sizeof(dp) - 1,
                    "%s\\%016llx-rs.spv",
                    dump,
                    (unsigned long long)spv_hash);
                FILE *f = fopen(dp, "rb");
                if (!f)
                {
                    f = fopen(dp, "wb");
                    if (f)
                    {
                        fwrite(cache->spv, 4, cache->words, f);
                        fclose(f);
                    }
                }
                else
                {
                    fclose(f);
                }
            }
            uint32_t *patched_spv = NULL;
            size_t patched_words = 0;
            log_rt_raygen_spv(cache->spv, cache->words);
            if (!spirv_patch_stereo_raygen(
                cache->spv,
                cache->words,
                &patched_spv,
                &patched_words,
                sd->stereo.left_eye_offset,
                sd->stereo.right_eye_offset,
                sd->stereo.convergence,
                sd->stereo.projection))
            {
                STEREO_LOG(
                    "RT_PATCH_FAILED p=%u stage=%u module=%p",
                    p,
                    s,
                    (void *)st->module);
                continue;
            }
            log_rt_raygen_spv(patched_spv, patched_words);
            if (dump)
            {
                uint64_t spv_hash = hash_spv(cache->spv, cache->words);
                char dp[512];
                _snprintf(
                    dp,
                    sizeof(dp) - 1,
                    "%s\\%016llx+rs.spv",
                    dump,
                    (unsigned long long)spv_hash);
                FILE *f = fopen(dp, "rb");
                if (!f)
                {
                    f = fopen(dp, "wb");
                    if (f)
                    {
                        fwrite(patched_spv, 4, patched_words, f);
                        fclose(f);
                    }
                }
                else
                {
                    fclose(f);
                }
            }
            VkShaderModuleCreateInfo smci = {
                .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                .codeSize = patched_words * sizeof(uint32_t),
                .pCode = patched_spv
            };
            VkShaderModule tmp_module = VK_NULL_HANDLE;
            VkResult patch_res = sd->real.CreateShaderModule(
                sd->real_device,
                &smci,
                NULL,
                &tmp_module);
            spirv_patched_free(patched_spv);
            if (patch_res != VK_SUCCESS)
            {
                STEREO_LOG(
                    "RT_PATCH_MODULE_CREATE_FAILED p=%u stage=%u result=%d",
                    p,
                    s,
                    patch_res);
                continue;
            }
            if (!patched_stages[p])
            {
                patched_stages[p] = calloc(ci->stageCount, sizeof(*patched_stages[p]));
                if (!patched_stages[p])
                {
                    sd->real.DestroyShaderModule(sd->real_device, tmp_module, NULL);
                    for (uint32_t q = 0; q <= p; q++) free(tmp_raygen_modules[q]);
                    free(patched_ci);
                    free(patched_stages);
                    free(tmp_raygen_modules);
                    return VK_ERROR_OUT_OF_HOST_MEMORY;
                }
                memcpy(patched_stages[p], ci->pStages, ci->stageCount * sizeof(*patched_stages[p]));
            }
            patched_stages[p][s].module = tmp_module;
            patched_stages[p][s].pNext=NULL;
            patched_ci[p].pStages = patched_stages[p];
            tmp_raygen_modules[p][s] = tmp_module;
            STEREO_LOG(
                "RT_PATCH_SUCCESS p=%u stage=%u original=%p patched=%p words=%zu",
                p,
                s,
                (void *)st->module,
                (void *)tmp_module,
                patched_words);
        }
        STEREO_LOG(
            "RT_PIPE p=%u stages=%u groups=%u recursion=%u layout=%p base=%p patched_raygen=%u",
            p,
            ci->stageCount,
            ci->groupCount,
            ci->maxPipelineRayRecursionDepth,
            (void *)ci->layout,
            (void *)ci->basePipelineHandle,
            patched_stages[p] != NULL);
        for (uint32_t s = 0; s < ci->stageCount; s++)
        {
            const VkPipelineShaderStageCreateInfo *st =
            patched_stages[p] ?
            &patched_stages[p][s] :
            &ci->pStages[s];
            STEREO_LOG(
                "RT_STAGE p=%u stage=%u vkstage=0x%x module=%p entry=%s",
                p,
                s,
                st->stage,
                (void*)st->module,
                st->pName ? st->pName : "(null)");
        }
        for (uint32_t g = 0; g < ci->groupCount; g++)
        {
            const VkRayTracingShaderGroupCreateInfoKHR *grp =
            &ci->pGroups[g];
            STEREO_LOG(
                "RT_GROUP p=%u group=%u type=0x%x general=%u closest=%u anyhit=%u intersection=%u",
                p,
                g,
                grp->type,
                grp->generalShader,
                grp->closestHitShader,
                grp->anyHitShader,
                grp->intersectionShader);
        }
    }
    VkResult res = sd->real.CreateRayTracingPipelinesKHR(
        sd->real_device,
        deferredOperation,
        pipelineCache,
        createInfoCount,
        patched_ci,
        pAllocator,
        pPipelines);
    STEREO_LOG(
        "RT_PIPE_CREATE_END result=%d first_pipeline=%p",
        res,
        (res == VK_SUCCESS && createInfoCount > 0) ?
        (void*)pPipelines[0] : NULL);
    for (uint32_t p = 0; p < createInfoCount; p++)
    {
        for (uint32_t s = 0; s < pCreateInfos[p].stageCount; s++)
        {
            VkShaderModule module = tmp_raygen_modules[p][s];
            if (module == VK_NULL_HANDLE)
                continue;
            if (sd->tmp_module_count < MAX_TMP_MODULES)
                sd->tmp_modules[sd->tmp_module_count++] = module;
            else
                sd->real.DestroyShaderModule(sd->real_device, module, NULL);
        }
        free(tmp_raygen_modules[p]);
        free(patched_stages[p]);
    }
    free(tmp_raygen_modules);
    free(patched_stages);
    free(patched_ci);
    return res;
}

/* ── vkDestroyShaderModule ───────────────────────────────────────────────── */
VKAPI_ATTR void VKAPI_CALL
stereo_DestroyShaderModule(VkDevice device, VkShaderModule sm,
                           const VkAllocationCallbacks *pAlloc)
{
    STEREO_LOG("CALLED stereo_DestroyShaderModule");
    StereoDevice *sd=stereo_device_from_handle(device);
    if (!sd) return;
    cache_remove(sd,sm);
    sd->real.DestroyShaderModule(sd->real_device,sm,pAlloc);
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_CreateShadersEXT(
    VkDevice device,
    uint32_t createInfoCount,
    const VkShaderCreateInfoEXT *pCreateInfos,
    const VkAllocationCallbacks *pAllocator,
    VkShaderEXT *pShaders)
{
    STEREO_LOG("CALLED stereo_CreateShadersEXT count=%u", createInfoCount);
    StereoDevice *sd=stereo_device_from_handle(device);
    if (!sd || !sd->real.CreateShadersEXT)
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    if (!sd->stereo.enabled)
        return sd->real.CreateShadersEXT(
            sd->real_device,
            createInfoCount,
            pCreateInfos,
            pAllocator,
            pShaders);
    VkShaderCreateInfoEXT *patched_infos = NULL;
    bool *patched_owned = NULL;
    if (createInfoCount) {
        patched_infos = calloc(createInfoCount, sizeof(*patched_infos));
        patched_owned = calloc(createInfoCount, sizeof(*patched_owned));
        if (!patched_infos || !patched_owned) {
            free(patched_infos);
            free(patched_owned);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        memcpy(patched_infos, pCreateInfos,
            (size_t)createInfoCount * sizeof(*patched_infos));
    }
    for (uint32_t i=0; i<createInfoCount; i++) {
        const VkShaderCreateInfoEXT *ci=&pCreateInfos[i];
        STEREO_LOG(
            "SHADER_OBJECT_CREATE i=%u stage=0x%x nextStage=0x%x flags=0x%x "
            "codeType=%u codeSize=%zu setLayouts=%u pSetLayouts=%p "
            "pushRanges=%u pPushConstantRanges=%p pNext=%p pName=%s pCode=%p",
            i,
            ci->stage,
            ci->nextStage,
            ci->flags,
            ci->codeType,
            ci->codeSize,
            ci->setLayoutCount,
            ci->pSetLayouts,
            ci->pushConstantRangeCount,
            ci->pPushConstantRanges,
            ci->pNext,
            ci->pName ? ci->pName : "<NULL>",
            ci->pCode);
        STEREO_LOG(
            "SHADER_OBJECT_FLAGS i=%u flags=0x%x LINK_STAGE=%u "
            "ALLOW_VARYING_SUBGROUP_SIZE=%u",
            i,
            ci->flags,
            (ci->flags & VK_SHADER_CREATE_LINK_STAGE_BIT_EXT) ? 1u : 0u,
            (ci->flags & VK_SHADER_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT_EXT) ? 1u : 0u);
    }
    for (uint32_t i=0; i<createInfoCount; i++) {
        const VkShaderCreateInfoEXT *ci=&pCreateInfos[i];
        if (ci->codeType == VK_SHADER_CODE_TYPE_BINARY_EXT) {
            STEREO_LOG(
                "SHADER_OBJECT_BINARY_REJECT i=%u stage=0x%x "
                "returning VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT",
                i,
                ci->stage);
            return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
        }
        STEREO_LOG(
            "SHADER_OBJECT_CHECK i=%u stage=0x%x codeType=%u expectedSpirv=%u "
            "pCode=%p codeSize=%zu stereo=%u",
            i,
            ci->stage,
            ci->codeType,
            VK_SHADER_CODE_TYPE_SPIRV_EXT,
            ci->pCode,
            ci->codeSize,
            sd->stereo.enabled ? 1u : 0u);
        if (!ci->pCode || ci->codeSize < 20) {
            STEREO_LOG(
                "SHADER_OBJECT_SKIP i=%u reason=no_code",
                i);
            continue;
        }
        if (ci->codeType != VK_SHADER_CODE_TYPE_SPIRV_EXT) {
            const uint32_t *probe = (const uint32_t *)ci->pCode;
            STEREO_LOG(
                "SHADER_OBJECT_NON_SPIRV_TYPE i=%u codeType=%u "
                "words=%zu pCode=%p",
                i,
                ci->codeType,
                ci->codeSize / sizeof(uint32_t),
                ci->pCode);
            STEREO_LOG(
                "SHADER_OBJECT_CODE i=%u "
                "w0=%08x w1=%08x w2=%08x w3=%08x "
                "w4=%08x w5=%08x w6=%08x w7=%08x",
                i,
                probe[0],
                probe[1],
                probe[2],
                probe[3],
                probe[4],
                probe[5],
                probe[6],
                probe[7]);
            STEREO_LOG(
                "SHADER_OBJECT_BYTES i=%u "
                "b0=%02x b1=%02x b2=%02x b3=%02x "
                "b4=%02x b5=%02x b6=%02x b7=%02x "
                "b8=%02x b9=%02x b10=%02x b11=%02x "
                "b12=%02x b13=%02x b14=%02x b15=%02x",
                i,
                ((const uint8_t *)ci->pCode)[0],
                ((const uint8_t *)ci->pCode)[1],
                ((const uint8_t *)ci->pCode)[2],
                ((const uint8_t *)ci->pCode)[3],
                ((const uint8_t *)ci->pCode)[4],
                ((const uint8_t *)ci->pCode)[5],
                ((const uint8_t *)ci->pCode)[6],
                ((const uint8_t *)ci->pCode)[7],
                ((const uint8_t *)ci->pCode)[8],
                ((const uint8_t *)ci->pCode)[9],
                ((const uint8_t *)ci->pCode)[10],
                ((const uint8_t *)ci->pCode)[11],
                ((const uint8_t *)ci->pCode)[12],
                ((const uint8_t *)ci->pCode)[13],
                ((const uint8_t *)ci->pCode)[14],
                ((const uint8_t *)ci->pCode)[15]);
            continue;
        }
        const uint32_t *in = (const uint32_t *)ci->pCode;
        size_t in_words = ci->codeSize / sizeof(uint32_t);
        uint32_t *patched = NULL;
        size_t out_words = 0;
        bool ok = false;
        STEREO_LOG(
            "SHADER_OBJECT_STAGE i=%u stage=0x%x VS=%u FS=%u",
            i,
            ci->stage,
            ci->stage == VK_SHADER_STAGE_VERTEX_BIT ? 1u : 0u,
            ci->stage == VK_SHADER_STAGE_FRAGMENT_BIT ? 1u : 0u);
        uint64_t spv_hash = hash_spv(in, in_words);
        if (stereo_skip_shader_patch(spv_hash))
        {
            STEREO_LOG(
                "SHADER_OBJECT_PATCH_SKIPPED i=%u stage=0x%x hash=%016llx",
                i,
                ci->stage,
                (unsigned long long)spv_hash);
            ok = false;
            patched = NULL;
            out_words = 0;
        }
        else if (ci->stage == VK_SHADER_STAGE_VERTEX_BIT) {
            ok = spirv_patch_stereo_vertex(
                &sd->stereo,
                in,
                in_words,
                &patched,
                &out_words,
                sd->stereo.left_eye_offset,
                sd->stereo.right_eye_offset,
                sd->stereo.convergence,
                true,
                false,
                false,
                NULL);
        } else if (ci->stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
            ok = spirv_patch_stereo_fs(
                in,
                in_words,
                &patched,
                &out_words);
        }
        STEREO_LOG(
            "SHADER_OBJECT_PATCH_RESULT i=%u stage=0x%x ok=%u patched=%p outWords=%zu",
            i,
            ci->stage,
            ok ? 1u : 0u,
            (void*)patched,
            out_words);
        const char *dump = getenv("VKS3D_DUMP_SPIRV");
        if (dump &&
            (ci->stage == VK_SHADER_STAGE_VERTEX_BIT ||
               ci->stage == VK_SHADER_STAGE_FRAGMENT_BIT)) {
            uint64_t spv_hash = hash_spv(in, in_words);
            char path[512];
            const char *stage_suffix =
            ci->stage == VK_SHADER_STAGE_VERTEX_BIT ? "-vso.spv" : "-fso.spv";
            _snprintf_s(
                path,
                sizeof(path),
                _TRUNCATE,
                "%s\\%016llx%s",
                dump,
                (unsigned long long)spv_hash,
                stage_suffix);
            FILE *fp = fopen(path, "rb");
            if (!fp) {
                fp = fopen(path, "wb");
                if (fp) {
                    fwrite(in, sizeof(uint32_t), in_words, fp);
                    fclose(fp);
                    STEREO_LOG(
                        "SHADER_OBJECT_DUMP_ORIGINAL i=%u stage=0x%x path=%s words=%zu hash=%016llx",
                        i,
                        ci->stage,
                        path,
                        in_words,
                        (unsigned long long)spv_hash);
                }
            } else {
                fclose(fp);
            }
        }
        if (ok && patched && out_words) {
            patched_infos[i].pCode = patched;
            patched_infos[i].codeSize =
            out_words * sizeof(uint32_t);
            patched_owned[i] = true;
            STEREO_LOG(
                "SHADER_OBJECT_PATCHED i=%u stage=0x%x "
                "oldWords=%zu newWords=%zu",
                i,
                ci->stage,
                in_words,
                out_words);
            if (dump) {
                uint64_t spv_hash = hash_spv(patched, out_words);
                char path[512];
                const char *stage_suffix =
                ci->stage == VK_SHADER_STAGE_VERTEX_BIT ? "+vso.spv" :
                ci->stage == VK_SHADER_STAGE_FRAGMENT_BIT ? "+fso.spv" : "+so.spv";
                _snprintf_s(
                    path,
                    sizeof(path),
                    _TRUNCATE,
                    "%s\\%016llx%s",
                    dump,
                    (unsigned long long)spv_hash,
                    stage_suffix);
                FILE *fp = fopen(path, "rb");
                if (!fp) {
                    fp = fopen(path, "wb");
                    if (fp) {
                        fwrite(patched, sizeof(uint32_t), out_words, fp);
                        fclose(fp);
                        STEREO_LOG(
                            "SHADER_OBJECT_DUMP i=%u stage=0x%x path=%s words=%zu hash=%016llx",
                            i,
                            ci->stage,
                            path,
                            out_words,
                            (unsigned long long)spv_hash);
                    }
                } else {
                    fclose(fp);
                }
            }
        } else if (ci->stage == VK_SHADER_STAGE_VERTEX_BIT ||
            ci->stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
            STEREO_LOG(
                "SHADER_OBJECT_PATCH_SKIP i=%u stage=0x%x "
                "codeType=%u words=%zu patched=%u",
                i,
                ci->stage,
                ci->codeType,
                in_words,
                ok ? 1u : 0u);
        }
    }
    for (uint32_t i=0; i<createInfoCount; i++) {
        STEREO_LOG(
            "SHADER_OBJECT_SUBMIT i=%u stage=0x%x nextStage=0x%x flags=0x%x "
            "codeType=%u codeSize=%zu pCode=%p patched=%u",
            i,
            patched_infos[i].stage,
            patched_infos[i].nextStage,
            patched_infos[i].flags,
            patched_infos[i].codeType,
            patched_infos[i].codeSize,
            patched_infos[i].pCode,
            patched_owned[i] ? 1u : 0u);
    }
    VkResult res=sd->real.CreateShadersEXT(
        sd->real_device,
        createInfoCount,
        patched_infos ? patched_infos : pCreateInfos,
        pAllocator,
        pShaders);
    for (uint32_t i=0; i<createInfoCount; i++) {
        if (patched_owned[i])
            free((void *)patched_infos[i].pCode);
    }
    free(patched_owned);
    free(patched_infos);
    STEREO_LOG("SHADER_OBJECT_CREATE_RESULT res=%d count=%u", res, createInfoCount);
    if (res == VK_SUCCESS && pShaders) {
        for (uint32_t i=0; i<createInfoCount; i++) {
            STEREO_LOG(
                "SHADER_OBJECT_HANDLE i=%u shader=%p stage=0x%x",
                i,
                (void *)(uintptr_t)pShaders[i],
                pCreateInfos[i].stage);
        }
    }
    return res;
}
VKAPI_ATTR void VKAPI_CALL
stereo_DestroyShaderEXT(
    VkDevice device,
    VkShaderEXT shader,
    const VkAllocationCallbacks *pAllocator)
{
    STEREO_LOG("CALLED stereo_DestroyShaderEXT shader=%p",
        (void *)(uintptr_t)shader);
    StereoDevice *sd=stereo_device_from_handle(device);
    if (!sd || !sd->real.DestroyShaderEXT)
        return;
    sd->real.DestroyShaderEXT(
        sd->real_device,
        shader,
        pAllocator);
}