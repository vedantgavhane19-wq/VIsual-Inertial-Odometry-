That explains the freeze. Your strings output confirms that design_2.dtbo is missing firmware-name, fpga_full, and zynqmp_reset—it only contains an empty /amba stub.   Because those entries are missing, xmutil loadapp design_2 never programmed design_2.bit.bin into the FPGA and never released the PL resets. When you ran devmem 0xB0000000, the ARM processor tried to read an unprogrammed, unclocked AXI slave and deadlocked the bus.Build a proper design_2.dtbo on the Kria that programs design_2.bit.bin, releases the PL resets, and safely switches M_AXI_HPM1_FPD to 32-bit via &afi0 (so 0x1C and 0x28 work without touching 0xFD615000):Install the Device Tree Compiler (dtc)Bashsudo apt update && sudo apt install -y device-tree-compiler
Verification: dtc --version prints the installed version without errors.Create and compile the corrected design_2.dtboRun this block to write design_2.dts and compile it directly into /lib/firmware/xilinx/design_2/design_2.dtbo:

Bash
cat << 'EOF' > ~/design_2.dts
/dts-v1/;
/plugin/;

/ {
    fragment@0 {
        target = <&fpga_full>;
        __overlay__ {
            #address-cells = <2>;
            #size-cells = <2>;
            firmware-name = "design_2.bit.bin";
            resets = <&zynqmp_reset 116>, <&zynqmp_reset 117>, <&zynqmp_reset 118>, <&zynqmp_reset 119>;
        };
    };

    fragment@1 {
        target = <&afi0>;
        __overlay__ {
            config-afi = <0 0x000>, <1 0x000>, <14 0x000>;
        };
    };
};
EOF
sudo dtc -@ -I dts -O dtb -o /lib/firmware/xilinx/design_2/design_2.dtbo ~/design_2.dts
sudo dtc -@ -I dts -O dtb -o /lib/firmware/xilinx/design_2/design_2.dtbo ~/design_2.dts
Verification: strings /lib/firmware/xilinx/design_2/design_2.dtbo now prints design_2.bit.bin, fpga_full, zynqmp_reset, and afi0.Load design_2 and verify in dmesg BEFORE running devmemBashsudo xmutil unloadapp
sudo xmutil loadapp design_2
cat /sys/class/fpga_manager/fpga0/state
dmesg | tail -n 15
Verification: state must print operating, and dmesg must show writing design_2.bit.bin to Xilinx ZynqMP FPGA Manager. Do not proceed to Step 4 unless design_2.bit.bin appears in dmesg.Verify 0xB0000000 and non-aligned register 0xB000001C (DST_LO)Once dmesg confirms the bitstream loaded:Bashsudo busybox devmem 0xB0000000 32
sudo busybox devmem 0xB000001C 32 0x39025800
sudo busybox devmem 0xB000001C 32
Verification: 0xB0000000 returns 0x00000004 (ap_idle=1) without freezing, and 0xB000001C reads back 0x39025800.
