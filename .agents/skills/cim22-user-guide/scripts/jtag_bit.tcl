# Run in a fresh vivado_lab batch client. Supply identifiers printed by
# the discovery calls so a reconnect or a second cable cannot change selection.
proc jtag_bit {args} {
    if {[llength $args] ni {1 2 4}} {
        error "Usage: jtag_bit.tcl SERVER ?TARGET? | SERVER TARGET DEVICE BIT_FILE"
    }
    lassign $args server target device bitfile
    if {[llength $args] == 4} {
        if {![file isfile $bitfile] || ![file readable $bitfile] ||
            ![string equal -nocase [file extension $bitfile] ".bit"]} {
            error "Expected a readable .bit file: $bitfile"
        }
        set bitfile [file normalize $bitfile]
    }

    open_hw_manager
    connect_hw_server -url $server
    set targets [get_hw_targets]
    if {[llength $args] == 1} {
        foreach item $targets { puts "TARGET $item" }
        return
    }
    if {$target ni $targets} { error "Target is absent: $target" }
    current_hw_target $target
    open_hw_target
    set devices [get_hw_devices -of_objects [current_hw_target]]
    if {[llength $args] == 2} {
        foreach item $devices { puts "DEVICE $item" }
        return
    }
    if {$device ni $devices} { error "Device is absent from target: $device" }
    set_property PROGRAM.FILE $bitfile $device
    puts "Programming $target / $device with $bitfile"
    program_hw_devices $device
    refresh_hw_device $device
    puts "JTAG programming complete: $device"
}

if {[catch {jtag_bit {*}$argv} message]} {
    puts stderr $message
    exit 1
}
