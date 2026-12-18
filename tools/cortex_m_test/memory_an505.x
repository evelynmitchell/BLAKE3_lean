/* ARM MPS2 AN505 (SSE-200 / Cortex-M33 Secure aliases per ARM DUI0647):
 *   0x1000_0000: 4 MiB ZBT SSRAM1 (Secure code/data)
 *   0x3800_0000: 4 MiB ZBT SSRAM2+3 (Secure SRAM) */
MEMORY
{
    FLASH (rx)  : ORIGIN = 0x10000000, LENGTH = 512K
    RAM   (rwx) : ORIGIN = 0x38000000, LENGTH = 512K
}

ENTRY(Reset);

SECTIONS
{
    .vector_table ORIGIN(FLASH) :
    {
        LONG(ORIGIN(RAM) + LENGTH(RAM));
        KEEP(*(.vector_table.reset_vector));
        KEEP(*(.vector_table.exceptions));
    } > FLASH

    .text : ALIGN(4)
    {
        *(.text .text.*);
        *(.rodata .rodata.*);
        . = ALIGN(4);
    } > FLASH

    .data : ALIGN(4)
    {
        _sdata = .;
        *(.data .data.*);
        . = ALIGN(4);
        _edata = .;
    } > RAM AT > FLASH
    _sidata = LOADADDR(.data);

    .bss (NOLOAD) : ALIGN(4)
    {
        _sbss = .;
        *(.bss .bss.*);
        *(COMMON);
        . = ALIGN(4);
        _ebss = .;
    } > RAM

    /DISCARD/ :
    {
        *(.ARM.exidx .ARM.exidx.*);
        *(.ARM.extab .ARM.extab.*);
    }
}
