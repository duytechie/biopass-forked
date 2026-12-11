set(UI_IPC_TEST ui_ipc_test)

add_executable(${UI_IPC_TEST} main.cpp)

target_link_libraries(${UI_IPC_TEST} PRIVATE
    biopass_core
)

add_test(NAME ui_ipc COMMAND ${UI_IPC_TEST})
