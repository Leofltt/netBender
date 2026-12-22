cmake_minimum_required(VERSION 3.15)
project(nn_bending VERSION ${CMAKE_PROJECT_VERSION})

# Helper function to configure a JUCE target with shared settings
function(configure_nn_bending_target target_name)
    juce_generate_juce_header(${target_name})

    # Source files
    target_sources(${target_name} PRIVATE
        PluginProcessor.cpp
        PluginProcessor.h
        PluginEditor.cpp
        PluginEditor.h
        ui/FlatLookAndFeel.cpp
        ui/FlatLookAndFeel.h
        ui/HeaderComponent.cpp
        ui/HeaderComponent.h
        ui/LayerBarComponent.cpp
        ui/LayerBarComponent.h
        ui/MutatePanel.cpp
        ui/MutatePanel.h
        ui/HarmonicsPanel.cpp
        ui/HarmonicsPanel.h
        ui/BridgePanel.cpp
        ui/BridgePanel.h
        ui/LatentControlPanel.cpp
        ui/LatentControlPanel.h
        ui/SidePanelComponent.cpp
        ui/SidePanelComponent.h
        ui/WeightBendingComponent.cpp
        ui/WeightBendingComponent.h
        ui/LatentTerrainComponent.cpp
        ui/LatentTerrainComponent.h
        ui/UIConstants.h
    )

    # Include directories
    target_include_directories(${target_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/ui"
        "${CMAKE_SOURCE_DIR}/backend"
        "${CMAKE_BINARY_DIR}/_deps"
    )

    # Compile flags and options
    target_compile_features(${target_name} PRIVATE cxx_std_20)
    target_compile_definitions(${target_name} PRIVATE
        JUCE_IGNORE_VST3_MISMATCHED_PARAMETER_ID_WARNING=1
        NOMINMAX=1
    )
    set_target_properties(${target_name} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        COPY_PLUGIN_AFTER_BUILD OFF
    )

    # Link dependencies
    target_link_libraries(${target_name} PRIVATE
        netbender_rtsan
        backend
        "${TORCH_LIBRARIES}"
        onnxruntime
        nlohmann_json::nlohmann_json
        juce::juce_audio_utils
        juce::juce_audio_processors
        juce::juce_audio_formats
        juce::juce_audio_devices
        juce::juce_audio_basics
        juce::juce_graphics
        juce::juce_gui_basics
        juce::juce_gui_extra
        juce::juce_data_structures
        juce::juce_events
        juce::juce_core
    )

    # Configure macOS link flags for dynamic library linking
    if (APPLE)
        set_target_properties(${target_name} PROPERTIES
            BUILD_WITH_INSTALL_RPATH TRUE
            INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib;${torch_dir}/libtorch/lib;${ort_extracted_dir}/lib;${CONDA_ENV_PATH}/lib;/Library/Application Support/NetBender/lib;@loader_path/;@loader_path/../Frameworks"
        )

        # Post-build library handling and local plugin installation
        get_target_property(active_targets ${target_name} JUCE_ACTIVE_PLUGIN_TARGETS)
        if (active_targets)
            foreach(sub_target IN LISTS active_targets)
                set_target_properties(${sub_target} PROPERTIES
                    BUILD_WITH_INSTALL_RPATH TRUE
                    INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib;${torch_dir}/libtorch/lib;${ort_extracted_dir}/lib;${CONDA_ENV_PATH}/lib;/Library/Application Support/NetBender/lib;@loader_path/;@loader_path/../Frameworks"
                )

                # Determine destination path for local installation
                set(COPY_DEST "")
                if (sub_target MATCHES ".*_AU$")
                    set(COPY_DEST "$ENV{HOME}/Library/Audio/Plug-Ins/Components/NetBender.component")
                elseif (sub_target MATCHES ".*_VST3$")
                    set(COPY_DEST "$ENV{HOME}/Library/Audio/Plug-Ins/VST3/NetBender.vst3")
                endif()

                if (NOT "${COPY_DEST}" STREQUAL "")
                    if (BUNDLE_DEPENDENCIES)
                        add_custom_command(
                            TARGET ${sub_target} POST_BUILD
                            COMMAND ${PYTHON_EXECUTABLE} "${CMAKE_SOURCE_DIR}/../install/dylib_fix.py"
                                -p "$<TARGET_FILE:${sub_target}>"
                                -l "${torch_dir}/libtorch" "${CMAKE_SOURCE_DIR}/support" "${ort_extracted_dir}/lib" "${CMAKE_BINARY_DIR}/_deps" "${CMAKE_SOURCE_DIR}/../env" "${HOMEBREW_PREFIX}"
                                --sign_id "${SIGN_ID}"
                                --entitlements "${CMAKE_CURRENT_SOURCE_DIR}/entitlements.plist"
                            COMMAND ${CMAKE_COMMAND} -E rm -rf "${COPY_DEST}"
                            COMMAND ${CMAKE_COMMAND} -E copy_directory "$<TARGET_FILE_DIR:${sub_target}>/../.." "${COPY_DEST}"
                            COMMENT "Bundling libraries, codesigning, and installing ${sub_target} to local plugin folder"
                            VERBATIM
                        )
                    else()
                        add_custom_command(
                            TARGET ${sub_target} POST_BUILD
                            COMMAND ${CMAKE_COMMAND} -E rm -rf "${COPY_DEST}"
                            COMMAND ${CMAKE_COMMAND} -E copy_directory "$<TARGET_FILE_DIR:${sub_target}>/../.." "${COPY_DEST}"
                            COMMAND codesign --force --deep --sign "${SIGN_ID}" "${COPY_DEST}"
                            COMMENT "Installing and codesigning ${sub_target} in local plugin folder"
                            VERBATIM
                        )
                    endif()
                else()
                    if (BUNDLE_DEPENDENCIES)
                        add_custom_command(
                            TARGET ${sub_target} POST_BUILD
                            COMMAND ${PYTHON_EXECUTABLE} "${CMAKE_SOURCE_DIR}/../install/dylib_fix.py"
                                -p "$<TARGET_FILE:${sub_target}>"
                                -l "${torch_dir}/libtorch" "${CMAKE_SOURCE_DIR}/support" "${ort_extracted_dir}/lib" "${CMAKE_BINARY_DIR}/_deps" "${CMAKE_SOURCE_DIR}/../env" "${HOMEBREW_PREFIX}"
                                --sign_id "${SIGN_ID}"
                                --entitlements "${CMAKE_CURRENT_SOURCE_DIR}/entitlements.plist"
                            COMMENT "Bundling libraries and codesigning ${sub_target}"
                            VERBATIM
                        )
                    else()
                        add_custom_command(
                            TARGET ${sub_target} POST_BUILD
                            COMMAND codesign --force --deep --sign "${SIGN_ID}" "$<TARGET_FILE_DIR:${sub_target}>/../.."
                            COMMENT "Codesigning ${sub_target}"
                            VERBATIM
                        )
                    endif()
                endif()
            endforeach()
        endif()
    elseif (WIN32)
        get_target_property(active_targets ${target_name} JUCE_ACTIVE_PLUGIN_TARGETS)
        if (active_targets)
            file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
            set(ALL_RUNTIME_DLLS ${TORCH_DLLS})
            if (ONNXRUNTIME_DLL AND EXISTS "${ONNXRUNTIME_DLL}")
                list(APPEND ALL_RUNTIME_DLLS "${ONNXRUNTIME_DLL}")
            endif()
            foreach(sub_target IN LISTS active_targets)
                # Copy LibTorch and ONNX Runtime DLLs next to the target executable or plugin binary
                if (ALL_RUNTIME_DLLS)
                    add_custom_command(
                        TARGET ${sub_target} POST_BUILD
                        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                            ${ALL_RUNTIME_DLLS}
                            "$<TARGET_FILE_DIR:${sub_target}>"
                        COMMENT "Copying runtime DLLs to $<TARGET_FILE_DIR:${sub_target}>"
                    )
                endif()

                # For VST3 plugin, install bundle to system and/or user VST3 directory
                if (sub_target MATCHES ".*_VST3$")
                    set(SRC_BUNDLE "${CMAKE_CURRENT_BINARY_DIR}/${target_name}_artefacts/$<CONFIG>/VST3/NetBender.vst3")
                    file(TO_CMAKE_PATH "$ENV{CommonProgramFiles}" CPF_DIR)
                    set(SYS_DEST "${CPF_DIR}/VST3/NetBender.vst3")

                    file(TO_CMAKE_PATH "$ENV{LOCALAPPDATA}" LAPPDATA_DIR)
                    set(USER_DEST "${LAPPDATA_DIR}/Programs/Common/VST3/NetBender.vst3")

                    set(CUSTOM_DEST "")
                    if (DEFINED ENV{VST3_INSTALL_PATH})
                        file(TO_CMAKE_PATH "$ENV{VST3_INSTALL_PATH}" VST3_DIR)
                        set(CUSTOM_DEST "${VST3_DIR}/NetBender.vst3")
                    endif()

                    add_custom_command(
                        TARGET ${sub_target} POST_BUILD
                        COMMAND ${CMAKE_COMMAND}
                            -D "SRC_BUNDLE=${SRC_BUNDLE}"
                            -D "SYS_DEST=${SYS_DEST}"
                            -D "USER_DEST=${USER_DEST}"
                            -D "CUSTOM_DEST=${CUSTOM_DEST}"
                            -P "${CMAKE_SOURCE_DIR}/../install/install_vst3_windows.cmake"
                        COMMENT "Installing VST3 plugin bundle..."
                        VERBATIM
                    )
                endif()
            endforeach()
        endif()
    endif()
endfunction()

# -------------------------------------------------------------------
# Plugin target (VST3 / AU)
# -------------------------------------------------------------------
juce_add_plugin(nn_bending_plugin
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    PLUGIN_MANUFACTURER_CODE FLTT
    PLUGIN_CODE Nnbd
    FORMATS VST3 AU
    PRODUCT_NAME "NetBender"
    COMPANY_NAME "leofltt"
)
configure_nn_bending_target(nn_bending_plugin)

# -------------------------------------------------------------------
# Standalone target
# -------------------------------------------------------------------
juce_add_plugin(nn_bending_standalone
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    PLUGIN_MANUFACTURER_CODE FLTT
    PLUGIN_CODE Nnbs
    FORMATS Standalone
    PRODUCT_NAME "NetBender"
    COMPANY_NAME "leofltt"
)
configure_nn_bending_target(nn_bending_standalone)

# -------------------------------------------------------------------
# Dedicated SA3 Sampler Standalone App
# -------------------------------------------------------------------
juce_add_gui_app(netbender_sampler
    PRODUCT_NAME "NetBenderSampler"
    COMPANY_NAME "leofltt"
)
juce_generate_juce_header(netbender_sampler)

target_sources(netbender_sampler PRIVATE
    sampler/SamplerApp.cpp
    sampler/WaveformView.cpp
    sampler/WaveformView.h
    sampler/ExportModal.cpp
    sampler/ExportModal.h
    sampler/PromptBendPanel.cpp
    sampler/PromptBendPanel.h
    sampler/SamplerLatentPanel.cpp
    sampler/SamplerLatentPanel.h
    sampler/SamplerWeightBendPanel.cpp
    sampler/SamplerWeightBendPanel.h
    sampler/SamplerWeightCanvas.cpp
    sampler/SamplerWeightCanvas.h
    sampler/SamplerMainComponent.cpp
    sampler/SamplerMainComponent.h
    ui/FlatLookAndFeel.cpp
    ui/FlatLookAndFeel.h
    ui/UIConstants.h
)

target_include_directories(netbender_sampler PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/ui"
    "${CMAKE_CURRENT_SOURCE_DIR}/sampler"
    "${CMAKE_SOURCE_DIR}/backend"
    "${CMAKE_SOURCE_DIR}/backend/sampler"
    "${CMAKE_BINARY_DIR}/_deps"
)

target_compile_features(netbender_sampler PRIVATE cxx_std_20)
target_compile_definitions(netbender_sampler PRIVATE
    NOMINMAX=1
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    $<$<OR:$<CONFIG:Debug>,$<CONFIG:RelWithDebInfo>>:NETBENDER_DEV_PROMPTS=1>
)
set_target_properties(netbender_sampler PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

target_link_libraries(netbender_sampler PRIVATE
    netbender_rtsan
    backend
    "${TORCH_LIBRARIES}"
    onnxruntime
    nlohmann_json::nlohmann_json
    juce::juce_audio_utils
    juce::juce_audio_processors
    juce::juce_audio_formats
    juce::juce_audio_devices
    juce::juce_audio_basics
    juce::juce_graphics
    juce::juce_gui_basics
    juce::juce_gui_extra
    juce::juce_data_structures
    juce::juce_events
    juce::juce_core
)

if (APPLE)
    set_target_properties(netbender_sampler PROPERTIES
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib;${torch_dir}/libtorch/lib;${ort_extracted_dir}/lib;${CONDA_ENV_PATH}/lib;/Library/Application Support/NetBender/lib;@loader_path/;@loader_path/../Frameworks"
    )
    add_custom_command(
        TARGET netbender_sampler POST_BUILD
        COMMAND codesign --force --deep --sign "${SIGN_ID}" "$<TARGET_BUNDLE_DIR:netbender_sampler>"
        COMMENT "Codesigning NetBenderSampler.app"
        VERBATIM
    )
endif()

add_custom_target(sampler_standalone DEPENDS netbender_sampler)
